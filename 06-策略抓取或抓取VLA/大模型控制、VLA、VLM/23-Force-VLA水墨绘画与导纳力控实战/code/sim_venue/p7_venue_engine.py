"""Unified AIRBOT P7 + G2P Watercolor Painting Simulation & Real-Robot Engine.

Integrates:
  1. Sub-millimeter FK-verified AIRBOT P7 (`7A12CW2644000127`) + actuated G2P (0..95 mm)
     + Orbbec Gemini 336L wrist camera + 2x6 sealed square-grid palette + silver wash basin + yellow sponge.
  2. Null-space posture-biased 5-DoF/6-DoF IK keeping J2/J4/J6/J7 ~25-45 deg away from all limits
     while holding a bare 0-deg da Vinci JUNIOR 303 #4 brush strictly vertical (-Z).
  3. All 6 hard-won real-robot lessons from the ROKAE milestone (`cdf8903a`):
       - Single-layer color registration (`紅蜻蜓` -> sky + scarlet only; `竹` -> green leaves on green stalk,
         black leaves on black stalk; `蘭` +8 mm rightward layout balance).
       - Gentle circular swirl wash at Z=18 mm (15 mm ABOVE metal basin floor -> zero handle pushback!).
       - 9 swirls after `sepia` black, 7 swirls after other colors + North-corridor (`+Y`) wet transit gate.
       - 3-spot capillary sponge blot (`0.8 s` dwell x 3 spots) so wash water never dilutes next pigment.
       - Rich grid-cell ink soak (`+2 mm` depth + `0.35 s` dwell + `±2 mm` wiggle) & <=8 strokes/dip cadence.
       - 3-point paper tilt plane compensation + continuous waypoint batching (`enable_blend=True`, zero air pauses)
         + low-effort G2P brush hold (`eff=[5.0]`, `spd=60 mm/s`).
  4. Honest physical MuJoCo canvas (`VenueHonestWatercolorCanvas`): deposits pigment ONLY where FK `brush_tip`
     physically contacts paper (`z <= z_paper + 0.4 mm`), tracking real ink depletion (`飛白`), water dilution,
     and cross-color contamination if washing is skipped, with live MuJoCo texture upload.
"""
from __future__ import annotations

import copy
import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

import sys
_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
PAINTING_ROOT = _CODE_ROOT
SIM_DIR = _paths.SIM_VENUE_DIR
V2_DIR = _paths.BOOKMARK_V2_DIR

import catalog as CAT  # noqa: E402
import layout as LY  # noqa: E402
import painter  # noqa: E402
from build_p7_venue_scene import (  # noqa: E402
    OUT_LAYOUT,
    OUT_XML,
    P7_BRUSH_TIP_X,
    P7_G2P_TCP_X,
    VENUE_LAYOUT,
    build_palette_grid_spec,
    build_venue_xml,
)

CALIB_FILE = _paths.out_root("calibration") / "venue_calibration.json"

# Standard balanced standby / photo-clear posture (+32 deg to north-corridor side so top_cam sees 100% of bookmark!)
P7_STANDBY_JOINTS = [0.55, -0.68, 0.0, -0.45, 0.0, 0.0, -0.88]
# Comfortable high hand-off pose (TCP Z≈380mm, ~27cm tip clearance) for operator presenting the brush into open G2P fingers
P7_HANDOFF_JOINTS = [0.0, -0.55, 0.0, -1.00, 0.0, 0.0, -1.38]


def apply_single_layer_brush_rules(cat: str, name: str, strokes: list) -> list:
    """Apply real-robot #4 watercolor brush single-layer & composition refinements (`cdf8903a` lessons):
      1. `紅蜻蜓`: keep ONLY `sky` (blue wings) and `scarlet` (red body/tail), removing fine `sepia`
         overlay lines that smear or mis-register on wet watercolor paper.
      2. `竹`: enforce 'green leaves strictly on green stalk, black leaves strictly on black stalk'
         by filtering out high `bronze` leaf/twig clusters detached above the `bronze` stalk top,
         AND filtering out low `sepia` leaves overlapping directly across the `bronze` stalk!
      3. `蘭`: shift +8.0 mm right (`+x` in bookmark mm, safely clamped inside `48.5 mm` right margin)
         per real-paper visual balance tuning.
    """
    if not strokes:
        return strokes

    if cat == "creature" and name == "紅蜻蜓":
        return [st for st in strokes if st.paint in ("sky", "scarlet")]

    if cat == "plant" and name == "竹":
        # Vertical bamboo culm segments have narrow x-span (<2.2 mm) and vertical y-span (>4.0 mm)
        bronze_stalk_pts = [
            p
            for st in strokes
            if st.paint == "bronze"
            and abs(st.pts[-1][0] - st.pts[0][0]) < 2.2
            and abs(st.pts[-1][1] - st.pts[0][1]) > 4.0
            for p in st.pts
        ]
        if bronze_stalk_pts:
            y_green_top = min(p[1] for p in bronze_stalk_pts)
            x_green_stalk = sum(p[0] for p in bronze_stalk_pts) / len(bronze_stalk_pts)
            filtered = []
            for st in strokes:
                if st.paint == "bronze":
                    st_min_y = min(p[1] for p in st.pts)
                    # Drop detached high green twigs/leaves placed up on the tall black stalk
                    if st_min_y < y_green_top - 6.0:
                        continue
                elif st.paint == "sepia":
                    # Also drop low sepia twigs/leaves (`y > y_green_top`) that cross right over the green stalk!
                    is_stalk_or_node = (
                        (abs(st.pts[-1][0] - st.pts[0][0]) < 2.5 and abs(st.pts[-1][1] - st.pts[0][1]) > 4.0)
                        or (abs(st.pts[-1][1] - st.pts[0][1]) < 1.5 and max(st.press) < 0.16)
                    )
                    if not is_stalk_or_node:
                        st_mean_y = sum(p[1] for p in st.pts) / len(st.pts)
                        st_max_x = max(p[0] for p in st.pts)
                        if st_mean_y > y_green_top - 2.0 and st_max_x > x_green_stalk - 1.5:
                            continue
                filtered.append(st)
            return filtered

    if cat == "plant" and name == "蘭":
        shifted = []
        for st in strokes:
            st_c = copy.copy(st)
            pts = np.asarray(st.pts, dtype=float).copy()
            max_x = float(pts[:, 0].max())
            dx = min(8.0, max(0.0, 48.2 - max_x))
            pts[:, 0] += dx
            st_c.pts = pts
            shifted.append(st_c)
        return shifted

    return list(strokes)


class VenueHonestWatercolorCanvas:
    """Contact-driven physical watercolor paper canvas (54.5 x 173 mm inner core):
      - Ink ONLY appears when MuJoCo FK `brush_tip` physically touches `z <= z_paper(x,y) + 0.0005`.
      - Tracks real physical brush state: `ink_load`, `water_load`, `brush_rgb`, `pigment_conc`,
        `dirty_residue`, and `strokes_since_dip`.
      - Unwashed color switches physically muddy the brush RGB; skipping sponge blot dilutes concentration!
    """

    def __init__(self, px_per_mm: int = 10, seed: int = 4):
        self.px = px_per_mm
        self.w_mm = 54.5
        self.h_mm = 173.0
        self.W = int(round(self.w_mm * self.px))   # 545
        self.H = int(round(self.h_mm * self.px))   # 1730
        self.seed = seed
        self._init_paper_fibers(seed)
        self.reset()

    def _init_paper_fibers(self, seed: int) -> None:
        rng = np.random.default_rng(seed)

        def noise(scale: int) -> np.ndarray:
            n = rng.random((self.H // scale + 3, self.W // scale + 3)).astype(np.float32)
            return cv2.resize(n, (self.W, self.H), interpolation=cv2.INTER_CUBIC)[: self.H, : self.W]

        self.grain = (0.5 * noise(2) + 0.3 * noise(5) + 0.2 * noise(14)) - 0.5
        self.edge_n = (0.6 * noise(6) + 0.4 * noise(18)) - 0.5
        self.flow = (0.5 * noise(30) + 0.5 * noise(70)) - 0.5

        base = rng.random((self.H, self.W)).astype(np.float32)
        self.streak: dict[int, np.ndarray] = {}
        for ang in range(0, 180, 15):
            k = np.zeros((31, 31), np.float32)
            c = 15
            dx, dy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            cv2.line(k, (int(c - dx * 15), int(c - dy * 15)), (int(c + dx * 15), int(c + dy * 15)), 1.0, 1)
            s = cv2.filter2D(base, -1, k / k.sum())
            self.streak[ang] = (s - s.mean()) / (s.std() + 1e-6)

    def reset(self) -> None:
        self.img = np.ones((self.H, self.W, 3), np.float32) * np.array((0.968, 0.948, 0.902), np.float32)
        self.img *= 1.0 + 0.030 * self.grain[..., None]
        u8 = np.clip(self.img * 255.0, 0, 255).astype(np.uint8)
        # Subtle inner bookmark border & top lanyard hole preview
        ins = int(round(2.0 * self.px))
        cv2.rectangle(u8, (ins, ins), (self.W - ins, self.H - ins), (206, 186, 148), max(1, int(0.22 * self.px)), cv2.LINE_AA)
        hole_c = (int(round(self.w_mm * 0.5 * self.px)), int(round(7.0 * self.px)))
        cv2.circle(u8, hole_c, int(round(2.5 * self.px)), (222, 214, 198), -1, cv2.LINE_AA)
        cv2.circle(u8, hole_c, int(round(2.5 * self.px)), (180, 162, 132), max(1, int(0.2 * self.px)), cv2.LINE_AA)
        self.img = u8.astype(np.float32) / 255.0

        # Physical brush state
        self.active_color: str | None = None
        self.brush_rgb = np.array((0.2, 0.2, 0.2), np.float32)
        self.ink_load: float = 0.0
        self.water_load: float = 0.15
        self.pigment_conc: float = 0.0
        self.dirty_residue: float = 0.0
        self.strokes_since_dip: int = 0
        self.total_dips: int = 0
        self.total_washes: int = 0
        self.total_blots: int = 0

        self._active_pts: list[tuple[float, float]] = []
        self._active_press: list[float] = []
        self._active_loads: list[float] = []
        self._active_soft: float = 0.06
        self._active_reach: float = 95.0
        self._base_before_stroke: np.ndarray | None = None

    def on_physical_wash_swirl(self, n_swirls: int) -> None:
        """Each swirl in the silver wash basin decays residual pigment exponentially and loads water."""
        decay = (0.56 ** max(1, n_swirls))
        self.dirty_residue *= decay
        self.pigment_conc *= decay
        self.ink_load = 0.0
        self.water_load = 1.0
        if self.dirty_residue < 0.02:
            self.dirty_residue = 0.0
            self.active_color = None
        self.total_washes += 1

    def on_physical_sponge_blot(self, n_spots: int, dwell_s: float) -> None:
        """3-spot capillary blot on yellow sponge removes excess wash water before next pigment dip."""
        absorb = min(0.88, 0.28 * n_spots * min(1.2, dwell_s / 0.6))
        self.water_load = max(0.12, self.water_load * (1.0 - absorb))
        self.total_blots += 1

    def on_physical_palette_dip(self, color_name: str) -> None:
        """Dipping into the 2x6 grid well loads fresh bottle-strength Ecoline pigment."""
        target_rgb = np.array(painter.PAINT[color_name][1], np.float32)
        if self.dirty_residue > 0.03 and self.active_color not in (None, color_name):
            w_old = min(0.45, self.dirty_residue)
            self.brush_rgb = (1.0 - w_old) * target_rgb + w_old * self.brush_rgb
        else:
            self.brush_rgb = target_rgb
        # Excess unblotted water slightly dilutes concentration (honest physics!)
        excess_water = max(0.0, self.water_load - 0.22)
        self.pigment_conc = float(np.clip(0.96 - 0.42 * excess_water, 0.45, 0.98))
        self.ink_load = 1.0
        self.dirty_residue = 0.85 if color_name == "sepia" else 0.65
        self.active_color = color_name
        self.strokes_since_dip = 0
        self.total_dips += 1

    def begin_stroke(self, soft: float = 0.06, reach: float = 110.0) -> None:
        self._active_pts = []
        self._active_press = []
        self._active_loads = []
        self._active_soft = float(soft)
        self._active_reach = max(25.0, float(reach))
        self._base_before_stroke = self.img.copy()

    def deposit_contact_mm(self, cx_mm: float, cy_mm: float, penetration_m: float) -> bool:
        """Deposit ink ONLY when penetration_m >= -0.0004 (brush tip within 0.4 mm / pressed into paper)."""
        if penetration_m < -0.0004 or self.ink_load <= 0.02 or self._base_before_stroke is None:
            return False
        if not (0.0 <= cx_mm <= self.w_mm and 0.0 <= cy_mm <= self.h_mm):
            return False

        # Map physical tip penetration (0.4..4.6 mm -> press 0.05..1.0)
        press = float(np.clip((penetration_m + 0.0003) / 0.0042, 0.05, 1.0))
        ds_mm = math.dist(self._active_pts[-1], (cx_mm, cy_mm)) if self._active_pts else 0.0
        ink_used = (ds_mm * (0.55 + 0.65 * press)) / self._active_reach if ds_mm > 0.0 else (0.015 * press)
        self.ink_load = max(0.06, self.ink_load - ink_used)

        self._active_pts.append((cx_mm, cy_mm))
        self._active_press.append(press)
        self._active_loads.append(self.ink_load)
        self._render_active_stroke()
        return True

    def end_stroke(self) -> None:
        if self._active_pts:
            self.strokes_since_dip += 1
        self._active_pts = []
        self._active_press = []
        self._active_loads = []
        self._base_before_stroke = None

    def _render_active_stroke(self) -> None:
        if not self._active_pts or self._base_before_stroke is None:
            return
        pts_arr = np.asarray(self._active_pts, dtype=float)
        press_arr = np.asarray(self._active_press, dtype=float)
        loads_arr = np.asarray(self._active_loads, dtype=float)
        if len(pts_arr) == 1:
            pts_rs, pr, ld = pts_arr, press_arr, loads_arr
        else:
            pts_rs, s = painter.resample(pts_arr, step=0.15)
            s_orig = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_arr, axis=0), axis=1))])
            denom = s_orig[-1] if s_orig[-1] > 1e-6 else 1.0
            s_norm = s / max(1e-6, s[-1]) * denom
            pr = np.interp(s_norm, s_orig, press_arr)
            ld = np.interp(s_norm, s_orig, loads_arr)

        widths = painter.brush_width(pr)
        soft = self._active_soft
        pad = float(widths.max()) + 2.0 + soft * 3.0
        x0 = max(0, int((pts_rs[:, 0].min() - pad) * self.px))
        x1 = min(self.W, int((pts_rs[:, 0].max() + pad) * self.px))
        y0 = max(0, int((pts_rs[:, 1].min() - pad) * self.px))
        y1 = min(self.H, int((pts_rs[:, 1].max() + pad) * self.px))
        if x1 <= x0 or y1 <= y0:
            return

        h, w = y1 - y0, x1 - x0
        mask = np.zeros((h, w), np.float32)
        lmap = np.zeros((h, w), np.float32)
        for (x, y), wd, l_val in zip(pts_rs, widths, ld):
            c = (int(round((x * self.px - x0) * 16)), int(round((y * self.px - y0) * 16)))
            r = max(1, int(round(wd / 2.0 * self.px * 16)))
            cv2.circle(mask, c, r, 1.0, -1, cv2.LINE_AA, 4)
            cv2.circle(lmap, c, r, float(l_val), -1, cv2.LINE_8, 4)

        sl = (slice(y0, y1), slice(x0, x1))
        m = painter._smooth(mask, 0.8 + soft * self.px * 0.85)
        support = np.clip(m * 12.0, 0.0, 1.0)
        m = np.clip((m + 0.20 * self.edge_n[sl] / (1.0 + 1.5 * soft) - 0.5) * (3.0 / (1.0 + 2.0 * soft)) + 0.5, 0.0, 1.0) * support

        load = np.clip(lmap, 0.0, 1.0)
        dry = np.clip((0.38 - load) / 0.38, 0.0, 1.0) * (mask > 0.01)
        if dry.max() > 0.0 and len(pts_arr) >= 2:
            dvec = pts_arr[-1] - pts_arr[0]
            ang = int(round(math.degrees(math.atan2(dvec[1], dvec[0])) % 180 / 15)) * 15 % 180
            stk = self.streak[ang][sl]
            keep = np.clip((stk - (dry * 2.3 - 1.15)) * 2.0, 0.0, 1.0)
            m = m * (1.0 - dry + dry * keep)

        inner = painter._smooth(m, 0.35 * self.px * (1.0 + soft))
        edge = np.clip(m - inner, 0.0, 1.0)
        dens = m * self.pigment_conc * (0.72 + 0.28 * load)
        dens *= (1.0 + 1.1 * max(0.0, 1.0 - 1.6 * soft) * edge) * (1.0 + 0.28 * self.flow[sl]) * (1.0 + 0.14 * self.grain[sl])
        dens = np.clip(dens, 0.0, 1.0)[..., None]

        self.img[sl] = self._base_before_stroke[sl] * (1.0 - dens * (1.0 - self.brush_rgb))

    def rgb_u8(self) -> np.ndarray:
        return np.clip(self.img * 255.0, 0, 255).astype(np.uint8)

    def png_bytes(self) -> bytes:
        bgr = cv2.cvtColor(self.rgb_u8(), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        return bytes(buf) if ok else b""


class P7VenuePaintingController:
    """Thread-safe MuJoCo 4.1 + optional Real `arm_p7_sdk` controller for AIRBOT P7 + G2P."""

    def __init__(self, mode: str = "sim", host: str = "192.168.25.201", port: int = 50071):
        self.lock = threading.RLock()
        self.mode = mode  # "sim" or "real"
        self.host = host
        self.port = port

        # Ensure XML exists
        if not OUT_XML.exists():
            OUT_XML.write_text(build_venue_xml(), encoding="utf-8")
            OUT_LAYOUT.write_text(json.dumps(VENUE_LAYOUT, ensure_ascii=False, indent=2), encoding="utf-8")

        self.layout = copy.deepcopy(VENUE_LAYOUT)
        if CALIB_FILE.exists():
            try:
                saved = json.loads(CALIB_FILE.read_text(encoding="utf-8"))
                self._apply_calibration_dict(saved)
            except Exception:
                pass

        self.model = mujoco.MjModel.from_xml_path(str(OUT_XML))
        self.data = mujoco.MjData(self.model)
        self.site_brush_tip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
        self.site_g2p_tcp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "p7_g2p_tcp")
        self.tex_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXTURE, "live_bookmark_tex")

        # Offscreen renderer (640x480 fast multi-cam rendering for web UI & verification)
        self._renderer: mujoco.Renderer | None = None
        self._tex_dirty = True
        self.canvas = VenueHonestWatercolorCanvas(px_per_mm=10, seed=4)

        # Initialize robot at comfortable standby pose holding brush (g2p closed = 0.0 mm)
        self.q_current = np.array(P7_STANDBY_JOINTS, dtype=float)
        self.g2p_opening_mm = 0.0
        self.collision_count = 0
        self.status_Phase = "idle"
        self.last_action_desc = "就绪（AIRBOT P7 + G2P 仿真已对齐）"
        self._sync_mujoco_state()

    def _ensure_renderer(self, width: int = 640, height: int = 480) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        return self._renderer

    def _sync_mujoco_state(self) -> None:
        self.data.qpos[:7] = self.q_current
        slide_m = float(np.clip(self.g2p_opening_mm, 0.0, 95.0)) * 0.0005  # 0..0.0475 m per finger
        self.data.qpos[7] = slide_m
        self.data.qpos[8] = slide_m
        self.data.ctrl[:7] = self.q_current
        self.data.ctrl[7] = slide_m
        mujoco.mj_forward(self.model, self.data)
        self.collision_count += self._count_vessel_collisions()

    def _count_vessel_collisions(self) -> int:
        hits = 0
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            pair = (n1, n2)
            if any(("brush_handle" in n or "brush_ferrule" in n) for n in pair) and any(("pal_" in n or "basin_" in n) for n in pair):
                hits += 1
        return hits

    def _upload_canvas_to_mujoco_tex(self) -> None:
        if self.tex_id < 0:
            return
        rgb = self.canvas.rgb_u8()
        tw = int(self.model.tex_width[self.tex_id])
        th = int(self.model.tex_height[self.tex_id])
        adr = int(self.model.tex_adr[self.tex_id])
        resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        resized = resized[::-1, ::-1].copy()
        if hasattr(self.model, "tex_nchannel"):
            nch = int(self.model.tex_nchannel[self.tex_id])
            if nch == 3:
                self.model.tex_data[adr : adr + tw * th * 3] = resized.reshape(-1)
            elif nch == 4:
                rgba = np.dstack([resized, np.full((th, tw), 255, dtype=np.uint8)])
                self.model.tex_data[adr : adr + tw * th * 4] = rgba.reshape(-1)
        else:
            self.model.tex_rgb[adr : adr + tw * th * 3] = resized.reshape(-1)
        self._tex_dirty = True

    def render_camera_jpeg(self, cam_name: str = "venue_overview", quality: int = 85) -> bytes:
        with self.lock:
            renderer = self._ensure_renderer(640, 480)
            if self._tex_dirty and self.tex_id >= 0:
                try:
                    mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, self.tex_id)
                except Exception:
                    pass
                self._tex_dirty = False
            renderer.update_scene(self.data, camera=cam_name)
            rgb = renderer.render()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            return bytes(buf) if ok else b""

    def render_camera_rgb(self, cam_name: str = "venue_overview") -> np.ndarray:
        with self.lock:
            renderer = self._ensure_renderer(640, 480)
            if self._tex_dirty and self.tex_id >= 0:
                try:
                    mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, self.tex_id)
                except Exception:
                    pass
                self._tex_dirty = False
            renderer.update_scene(self.data, camera=cam_name)
            return renderer.render().copy()

    # -------------------- Coordinate & Calibration Helpers --------------------
    def _apply_calibration_dict(self, cal: dict) -> None:
        bm = self.layout["bookmark"]
        for k in ("x_core_top", "y_mid", "yaw_deg", "paper_top_z", "slope_dz_dx", "slope_dz_dy"):
            if k in cal:
                bm[k] = float(cal[k])
        if "palette_box_center_xy" in cal:
            self.layout["palette_2x6"] = build_palette_grid_spec(
                tuple(cal["palette_box_center_xy"]),
                float(cal.get("palette_box_yaw_deg", 0.0)),
            )
            if "palette_dip_z" in cal:
                self.layout["palette_2x6"]["dip_z"] = float(cal["palette_dip_z"])
        if "wash_basin_pos" in cal:
            self.layout["wash_basin"]["pos"] = [float(x) for x in cal["wash_basin_pos"]]
        if "wash_swirl_z" in cal:
            self.layout["wash_basin"]["swirl_z"] = float(cal["wash_swirl_z"])
        if "sponge_pos" in cal:
            self.layout["sponge"]["pos"] = [float(x) for x in cal["sponge_pos"]]
        if "sponge_blot_z" in cal:
            self.layout["sponge"]["blot_z"] = float(cal["sponge_blot_z"])

    def save_calibration(self, updates: dict) -> dict:
        with self.lock:
            cur = {}
            if CALIB_FILE.exists():
                try:
                    cur = json.loads(CALIB_FILE.read_text(encoding="utf-8"))
                except Exception:
                    cur = {}
            cur.update(updates)
            CALIB_FILE.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
            self._apply_calibration_dict(cur)
            return cur

    def z_paper_at(self, x: float, y: float) -> float:
        bm = self.layout["bookmark"]
        x_ref = bm["x_core_top"] + 0.0865
        y_ref = bm["y_mid"]
        return (
            bm["paper_top_z"]
            + bm["slope_dz_dx"] * (x - x_ref)
            + bm["slope_dz_dy"] * (y - y_ref)
        )

    def core_mm_to_desk_xy(self, cx_mm: float, cy_mm: float) -> tuple[float, float]:
        bm = self.layout["bookmark"]
        # Guard safe margin (avoid bottom 15 mm metal clip and outer border)
        cx_c = float(np.clip(cx_mm, 3.0, bm["core_w_mm"] - 3.0))
        cy_c = float(np.clip(cy_mm, 11.0, bm["core_h_mm"] - bm["clamp_margin_bottom_mm"]))
        lx = cy_c / 1000.0
        ly = (cx_c - bm["core_w_mm"] * 0.5) / 1000.0
        yaw = math.radians(bm["yaw_deg"])
        ca, sa = math.cos(yaw), math.sin(yaw)
        wx = bm["x_core_top"] + ca * lx - sa * ly
        wy = bm["y_mid"] + sa * lx + ca * ly
        return wx, wy

    def desk_xy_to_core_mm(self, wx: float, wy: float) -> tuple[float, float]:
        bm = self.layout["bookmark"]
        dx = wx - bm["x_core_top"]
        dy = wy - bm["y_mid"]
        yaw = math.radians(bm["yaw_deg"])
        ca, sa = math.cos(yaw), math.sin(yaw)
        lx = ca * dx + sa * dy
        ly = -sa * dx + ca * dy
        cy_mm = lx * 1000.0
        cx_mm = ly * 1000.0 + bm["core_w_mm"] * 0.5
        return cx_mm, cy_mm

    def press_to_target_z(self, press: float, x: float, y: float) -> float:
        """Firm baseline contact (+1.6..4.2 mm bristle bend) guaranteeing top sun (`夕陽`) touches cleanly."""
        p = float(np.clip(press, 0.06, 1.0))
        depth = 0.0014 + 0.0028 * p
        return self.z_paper_at(x, y) - depth

    # -------------------- Posture-Biased 5-DoF / 6-DoF IK --------------------
    def solve_brush_ik(
        self,
        tip_xyz: tuple[float, float, float] | np.ndarray,
        q_seed: np.ndarray | None = None,
        margin_deg: float = 4.0,
    ) -> tuple[np.ndarray, float]:
        """Solve 7-DOF IK for `brush_tip` at `tip_xyz` with brush shaft pointing strictly downward (-Z_world)
        and null-space posture bias keeping J2, J4, J6, J7 comfortably centered far from limits!
        """
        target = np.asarray(tip_xyz, dtype=float)
        margin = math.radians(margin_deg)
        q_lo = self.model.jnt_range[:7, 0] + margin
        q_hi = self.model.jnt_range[:7, 1] - margin

        az = math.atan2(float(target[1]), float(target[0]))
        q_comfy = np.clip(
            np.array([az, -0.82, 0.0, -0.38, 0.0, 0.0, -1.10], dtype=float),
            q_lo,
            q_hi,
        )

        # Desired brush shaft (+X of tool/brush_tip) is [0, 0, -1] on contact/low hover;
        # for high rim-clearing air travel (z > 0.040 m), tilt forward slightly (~15 deg) so J7 keeps >20 deg margin!
        rad_xy = np.array([math.cos(az), math.sin(az), 0.0])
        air_tilt = math.radians(15.0) if float(target[2]) > 0.040 else 0.0
        x_des = np.array([0.0, 0.0, -math.cos(air_tilt)]) + math.sin(air_tilt) * rad_xy
        x_des /= np.linalg.norm(x_des)
        y_des = np.cross(np.array([0.0, 0.0, 1.0]), rad_xy)
        if np.linalg.norm(y_des) < 1e-6:
            y_des = np.array([0.0, 1.0, 0.0])
        y_des /= np.linalg.norm(y_des)
        z_des = np.cross(x_des, y_des)
        z_des /= np.linalg.norm(z_des)

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        q_save = self.data.qpos[:7].copy()

        def _solve_from(seed_q: np.ndarray, max_iter: int = 75) -> tuple[np.ndarray, float]:
            q = np.clip(seed_q.copy(), q_lo, q_hi)
            for _ in range(max_iter):
                self.data.qpos[:7] = q
                mujoco.mj_forward(self.model, self.data)
                p_cur = self.data.site_xpos[self.site_brush_tip]
                R_cur = self.data.site_xmat[self.site_brush_tip].reshape(3, 3)

                ep = target - p_cur
                # Shaft vertical error (high weight) + yaw alignment around shaft (gentle weight keeping J6 ~ 0)
                e_shaft = np.cross(R_cur[:, 0], x_des)
                e_yaw = np.cross(R_cur[:, 2], z_des) * 0.25
                er = e_shaft + e_yaw

                pos_err = float(np.linalg.norm(ep))
                shaft_deg = float(math.degrees(math.asin(min(1.0, np.linalg.norm(e_shaft)))))
                if pos_err < 2.5e-4 and shaft_deg < 0.35:
                    break

                mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_brush_tip)
                Jp, Jr = jacp[:, :7], jacr[:, :7]
                J = np.vstack([Jp, Jr * 0.45])
                err6 = np.concatenate([ep, er * 0.45])

                JJT = J @ J.T + (0.018 ** 2) * np.eye(6)
                J_pinv = J.T @ np.linalg.inv(JJT)
                null_proj = np.eye(7) - J_pinv @ J
                dq_null = 0.08 * (q_comfy - q)
                dq = J_pinv @ err6 + null_proj @ dq_null
                q = np.clip(q + np.clip(dq, -0.20, 0.20), q_lo, q_hi)

            self.data.qpos[:7] = q
            mujoco.mj_forward(self.model, self.data)
            final_mm = float(np.linalg.norm(target - self.data.site_xpos[self.site_brush_tip]) * 1000.0)
            return q, final_mm

        try:
            seeds = []
            if q_seed is not None:
                seeds.append(q_seed)
            seeds.extend([
                q_comfy,
                np.array([az, -1.15, 0.0, -0.08, 0.0, 0.0, -0.50]),
                np.array([az, -0.98, 0.0, -0.22, 0.0, 0.0, -0.95]),
                np.array([az, -0.62, 0.0, -0.68, 0.0, 0.0, -1.25]),
                np.array([az + 0.20, -0.85, -0.25, -0.45, 0.15, 0.10, -1.05]),
                np.array([az - 0.20, -0.85,  0.25, -0.45, -0.15, -0.10, -1.05]),
            ])
            best_q, best_err = None, 1e9
            for s in seeds:
                qc, ec = _solve_from(s)
                if ec < best_err:
                    best_q, best_err = qc, ec
                if best_err < 0.40:
                    break
            return best_q, best_err
        finally:
            self.data.qpos[:7] = q_save
            mujoco.mj_forward(self.model, self.data)

    # -------------------- Motion & Process Primitives --------------------
    def _execute_joint_path(
        self,
        waypoints_q: list[np.ndarray],
        vel_scale: float = 0.35,
        sim_speed: float = 3.0,
        deposit_stroke: bool = False,
        stop_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Execute a smooth joint waypoint sequence in `sim` or `real` mode."""
        if not waypoints_q:
            return True

        if self.mode == "real":
            return self._execute_real_p7_waypoints(waypoints_q, vel_scale=vel_scale)

        # Simulation mode: interpolate smoothly in joint space, check collisions, and deposit honest ink!
        for q_goal in waypoints_q:
            if stop_check and stop_check():
                return False
            with self.lock:
                q_start = self.q_current.copy()
            dq_max = float(np.max(np.abs(q_goal - q_start)))
            n_steps = max(2, int(math.ceil(dq_max / 0.025)))
            step_dt = (0.012 / max(0.25, sim_speed)) / max(0.15, vel_scale)
            for k in range(1, n_steps + 1):
                if stop_check and stop_check():
                    return False
                alpha = k / n_steps
                with self.lock:
                    self.q_current = (1.0 - alpha) * q_start + alpha * q_goal
                    self._sync_mujoco_state()
                    if deposit_stroke:
                        tip = self.data.site_xpos[self.site_brush_tip]
                        cx_mm, cy_mm = self.desk_xy_to_core_mm(float(tip[0]), float(tip[1]))
                        z_pap = self.z_paper_at(float(tip[0]), float(tip[1]))
                        self.canvas.deposit_contact_mm(cx_mm, cy_mm, z_pap - float(tip[2]))
                if sim_speed < 50.0 and k % 2 == 0:
                    time.sleep(min(0.015, step_dt))
        with self.lock:
            if deposit_stroke:
                self._upload_canvas_to_mujoco_tex()
        return True

    def _execute_real_p7_waypoints(self, waypoints_q: list[np.ndarray], vel_scale: float = 0.20) -> bool:
        """Send continuous blended joint waypoints to real AIRBOT P7 (`192.168.25.201:50071`)."""
        from arm_p7_sdk import AirbotClient, Controller, JointMoveOptions, JointWaypointsMoveOptions

        vel_s = float(np.clip(vel_scale, 0.05, 0.65))
        acc_s = float(np.clip(vel_s * 0.85, 0.05, 0.55))
        pts = [[round(float(v), 5) for v in q[:7]] for q in waypoints_q]

        with AirbotClient(backend="grpc", host=self.host, port=self.port, client_name="p7-bookmark-painter") as client:
            if not client.acquire_control(lease_ms=20000, renew_period_s=5.0):
                raise RuntimeError("无法获取 AIRBOT P7 控制权租约（请确认其他控制脚本已退出）")
            switched = False
            try:
                if not client.switch_controller(Controller.planning_control, timeout_ms=8000):
                    raise RuntimeError("切换 Controller.planning_control 失败")
                switched = True
                if len(pts) == 1:
                    opt = JointMoveOptions(
                        motion_type="ptp",
                        velocity_scaling_factor=vel_s,
                        acceleration_scaling_factor=acc_s,
                        blocking=True,
                    )
                    ok = client.move_joint(pts[0], opt, timeout_ms=20000)
                else:
                    segs = [
                        JointWaypointsMoveOptions(
                            motion_type="ptp",
                            sampling_time=0.01,
                            min_blend_radius=0.004,
                            enable_blend=True,
                            velocity_scaling_factor=vel_s,
                            acceleration_scaling_factor=acc_s,
                            blocking=True,
                        )
                        for _ in range(len(pts) - 1)
                    ]
                    wopt = JointWaypointsMoveOptions(
                        motion_type="ptp",
                        sampling_time=0.01,
                        min_blend_radius=0.004,
                        enable_blend=True,
                        velocity_scaling_factor=vel_s,
                        acceleration_scaling_factor=acc_s,
                        segments=segs,
                        blocking=True,
                    )
                    ok = client.move_joint_waypoints(pts, wopt, timeout_ms=max(25000, 3500 * len(pts)))
                with self.lock:
                    self.q_current = waypoints_q[-1].copy()
                    self._sync_mujoco_state()
                return bool(ok)
            finally:
                if switched:
                    try:
                        client.switch_controller(Controller.idle, timeout_ms=5000)
                    except Exception:
                        pass
                client.release_control()

    def command_g2p_gripper(self, opening_mm: float, eff: float = 5.5, speed_mm_s: float = 60.0) -> dict[str, Any]:
        """Control AIRBOT G2P gripper (`0..95 mm`). Uses gentle `eff=5.5`, `speed=60 mm/s` for brush safety!"""
        target_mm = float(np.clip(opening_mm, 0.0, 95.0))
        eff_c = float(np.clip(eff, 2.0, 25.0))
        spd_c = float(np.clip(speed_mm_s, 15.0, 300.0))

        if self.mode == "real":
            from arm_p7_sdk import AirbotClient, EEFControlMode, EEFMoveOptions
            with AirbotClient(backend="grpc", host=self.host, port=self.port, client_name="p7-g2p-panel") as client:
                if not client.acquire_control(lease_ms=15000, renew_period_s=5.0):
                    return {"ok": False, "error": "无法获取 P7 控制权租约"}
                try:
                    if not client.switch_eef_control_mode(EEFControlMode.csp):
                        return {"ok": False, "error": "切换 G2P CSP 模式失败"}
                    client.set_eef_speed(spd_c)
                    opt = EEFMoveOptions(eff=[eff_c], blocking=True)
                    ok = client.move_eef([target_mm], opt, timeout_ms=8000)
                    time.sleep(0.3)
                    st = client.get_eef_joint_state()
                    meas_mm = float(st.eef_pos[0]) if (st and st.eef_pos) else target_mm
                finally:
                    try:
                        client.switch_eef_control_mode(EEFControlMode.idle)
                    except Exception:
                        pass
                    client.release_control()
            with self.lock:
                self.g2p_opening_mm = meas_mm
                self._sync_mujoco_state()
            return {"ok": bool(ok), "mode": "real", "opening_mm": round(meas_mm, 2), "eff": eff_c, "speed_mm_s": spd_c}

        # Sim mode: animate smooth finger opening/closing (stops at 0.0 mm flush on Ø8.4 mm brush handle)
        with self.lock:
            start_mm = self.g2p_opening_mm
        for k in range(1, 9):
            with self.lock:
                self.g2p_opening_mm = start_mm + (target_mm - start_mm) * (k / 8.0)
                self._sync_mujoco_state()
            time.sleep(0.015)
        return {"ok": True, "mode": "sim", "opening_mm": round(target_mm, 2), "eff": eff_c, "speed_mm_s": spd_c}

    def _safe_lift_if_low(self, sim_speed: float = 4.0) -> None:
        """Always lift vertically to `z_high_travel` before large J1 swings so the brush never clips a rim!"""
        with self.lock:
            tip = self.data.site_xpos[self.site_brush_tip].copy()
        z_high = self.layout["z_ clearances"]["z_high_travel"]
        if float(tip[2]) < z_high - 0.004:
            q_up, err = self.solve_brush_ik((float(tip[0]), float(tip[1]), z_high), q_seed=self.q_current)
            if err < 3.0:
                self._execute_joint_path([q_up], vel_scale=0.35, sim_speed=sim_speed)

    def move_to_standby(self, sim_speed: float = 4.0) -> bool:
        self.status_Phase = "standby"
        self.last_action_desc = "回到无遮挡平衡待机位"
        self._safe_lift_if_low(sim_speed=sim_speed)
        return self._execute_joint_path([np.array(P7_STANDBY_JOINTS, dtype=float)], vel_scale=0.35, sim_speed=sim_speed)

    def move_to_brush_handoff(self, sim_speed: float = 4.0) -> bool:
        self.status_Phase = "handoff"
        self.last_action_desc = "移至递笔位姿"
        self._safe_lift_if_low(sim_speed=sim_speed)
        return self._execute_joint_path([np.array(P7_HANDOFF_JOINTS, dtype=float)], vel_scale=0.25, sim_speed=sim_speed)

    def wash_and_blot_brush(
        self,
        prev_color: str | None = None,
        sim_speed: float = 3.0,
        stop_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Execute ROKAE-verified gentle swirl wash (NEVER bottom-smashing!) + 3-spot sponge blot via North Gate."""
        wb = self.layout["wash_basin"]
        sp = self.layout["sponge"]
        z_high = self.layout["z_ clearances"]["z_high_travel"]
        gate_xy = self.layout["north_gate_xy"]
        bx, by, _ = wb["pos"]
        swirl_z = wb["swirl_z"]
        rad = wb["swirl_radius"]
        n_swirls = 9 if prev_color == "sepia" else 7

        self.status_Phase = "washing"
        self.last_action_desc = f"银盆轻涮洗笔 ({n_swirls} 圈，不顶盆底)"

        pts_xyz = [
            (gate_xy[0], gate_xy[1], z_high),
            (bx, by, z_high),
            (bx, by, swirl_z),
        ]
        for i in range(n_swirls):
            ang = 2.0 * math.pi * (i / 4.0)
            pts_xyz.append((bx + rad * math.cos(ang), by + rad * math.sin(ang), swirl_z))
        # Gentle side-wall hover drip-off inside basin before lifting
        pts_xyz.append((bx, by, wb["water_surface_z"] + 0.008))
        pts_xyz.append((bx, by, z_high))

        q_seed = self.q_current.copy()
        q_wash = []
        for p in pts_xyz:
            q_sol, err = self.solve_brush_ik(p, q_seed=q_seed)
            if err > 2.5:
                raise RuntimeError(f"Wash IK error {err:.2f} mm at {p}")
            q_wash.append(q_sol)
            q_seed = q_sol
        if not self._execute_joint_path(q_wash, vel_scale=0.32, sim_speed=sim_speed, stop_check=stop_check):
            return False
        with self.lock:
            self.canvas.on_physical_wash_swirl(n_swirls)

        # 3-Spot Capillary Sponge Blot (`0.8 s` dwell x 3 spots)
        self.last_action_desc = "黄色海绵 3 点停留吸水 (0.8s × 3)"
        spx, spy, _ = sp["pos"]
        blot_z = sp["blot_z"]
        hover_z = sp["surface_z"] + 0.014

        q_enter, _ = self.solve_brush_ik((spx, spy, z_high), q_seed=self.q_current)
        if not self._execute_joint_path([q_enter], vel_scale=0.35, sim_speed=sim_speed, stop_check=stop_check):
            return False

        for ox, oy in sp["blot_offsets_xy"]:
            if stop_check and stop_check():
                return False
            q_dn, _ = self.solve_brush_ik((spx + ox, spy + oy, blot_z), q_seed=self.q_current)
            q_up, _ = self.solve_brush_ik((spx + ox, spy + oy, hover_z), q_seed=q_dn)
            if not self._execute_joint_path([q_dn], vel_scale=0.18, sim_speed=sim_speed, stop_check=stop_check):
                return False
            time.sleep(0.8 / max(1.0, sim_speed) if self.mode == "sim" else 0.8)
            if not self._execute_joint_path([q_up], vel_scale=0.25, sim_speed=sim_speed, stop_check=stop_check):
                return False

        q_exit1, _ = self.solve_brush_ik((spx, spy, z_high), q_seed=self.q_current)
        q_exit2, _ = self.solve_brush_ik((gate_xy[0], gate_xy[1], z_high), q_seed=q_exit1)
        if not self._execute_joint_path([q_exit1, q_exit2], vel_scale=0.38, sim_speed=sim_speed, stop_check=stop_check):
            return False

        with self.lock:
            self.canvas.on_physical_sponge_blot(len(sp["blot_offsets_xy"]), 0.8)
        return True

    def dip_palette_color(
        self,
        color_name: str,
        sim_speed: float = 3.0,
        stop_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Dip into the specified 2x6 square grid cell (+2 mm rich soak + 0.35s dwell + ±2 mm wiggle)."""
        pal = self.layout["palette_2x6"]
        if color_name not in pal["cells"]:
            raise KeyError(f"Unknown palette color: {color_name}")
        cell = pal["cells"][color_name]
        wx, wy = cell["xy"]
        dip_z = pal["dip_z"]
        z_high = self.layout["z_ clearances"]["z_high_travel"]

        self.status_Phase = "dipping"
        self.last_action_desc = f"蘸取 2×6 方格颜料：{cell['label']} ({color_name})"

        q0, _ = self.solve_brush_ik((wx, wy, z_high), q_seed=self.q_current)
        q1, err1 = self.solve_brush_ik((wx, wy, dip_z), q_seed=q0)
        q_w1, _ = self.solve_brush_ik((wx + 0.002, wy, dip_z), q_seed=q1)
        q_w2, _ = self.solve_brush_ik((wx - 0.002, wy, dip_z), q_seed=q_w1)
        q_up, _ = self.solve_brush_ik((wx, wy, z_high), q_seed=q_w2)
        if err1 > 2.0:
            raise RuntimeError(f"Palette dip IK error {err1:.2f} mm for {color_name}")

        if not self._execute_joint_path([q0, q1, q_w1, q_w2], vel_scale=0.24, sim_speed=sim_speed, stop_check=stop_check):
            return False
        time.sleep(0.35 / max(1.0, sim_speed) if self.mode == "sim" else 0.35)
        with self.lock:
            self.canvas.on_physical_palette_dip(color_name)
        return self._execute_joint_path([q_up], vel_scale=0.35, sim_speed=sim_speed, stop_check=stop_check)

    def execute_stroke(
        self,
        stroke: Any,
        sim_speed: float = 3.0,
        stop_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Execute a single watercolor stroke with automatic re-dip check and continuous blended waypoints."""
        # Re-dip automatically if ink load ran low (<0.30) or >=8 strokes since last dip or explicit `stroke.dip`
        need_redip = (
            self.canvas.active_color != stroke.paint
            or self.canvas.ink_load < 0.30
            or self.canvas.strokes_since_dip >= 8
        )
        if need_redip:
            if not self.dip_palette_color(stroke.paint, sim_speed=sim_speed, stop_check=stop_check):
                return False

        self.status_Phase = "painting"
        pts_mm = np.asarray(stroke.pts, dtype=float)
        press_arr = np.asarray(stroke.press, dtype=float)
        # Subsample dense 80-pt curves to <= 16 smooth robot waypoints (~1.5 mm chord fidelity)
        if len(pts_mm) > 16:
            idxs = np.linspace(0, len(pts_mm) - 1, 16).round().astype(int)
            idxs = np.unique(idxs)
            pts_mm = pts_mm[idxs]
            press_arr = press_arr[idxs]

        z_lift = self.layout["z_ clearances"]["z_stroke_lift"]
        x0, y0 = self.core_mm_to_desk_xy(float(pts_mm[0, 0]), float(pts_mm[0, 1]))
        xn, yn = self.core_mm_to_desk_xy(float(pts_mm[-1, 0]), float(pts_mm[-1, 1]))

        # Fast air transit to stroke start hover
        q_hover_start, err0 = self.solve_brush_ik((x0, y0, z_lift), q_seed=self.q_current)
        if err0 > 2.0:
            raise RuntimeError(f"Stroke start IK error {err0:.2f} mm at ({x0:.3f}, {y0:.3f})")
        if not self._execute_joint_path([q_hover_start], vel_scale=0.45, sim_speed=sim_speed, deposit_stroke=False, stop_check=stop_check):
            return False

        # Continuous contact stroke batch (zero mid-stroke pauses!)
        q_seed = q_hover_start
        q_contact = []
        for (cx, cy), pr in zip(pts_mm, press_arr):
            wx, wy = self.core_mm_to_desk_xy(float(cx), float(cy))
            wz = self.press_to_target_z(float(pr), wx, wy)
            qs, err = self.solve_brush_ik((wx, wy, wz), q_seed=q_seed)
            if err > 2.0:
                raise RuntimeError(f"Stroke point IK error {err:.2f} mm at ({wx:.3f}, {wy:.3f}, {wz:.3f})")
            q_contact.append(qs)
            q_seed = qs

        with self.lock:
            self.canvas.begin_stroke(soft=getattr(stroke, "soft", 0.06), reach=getattr(stroke, "reach", 110.0))
        try:
            ok = self._execute_joint_path(q_contact, vel_scale=0.20, sim_speed=sim_speed, deposit_stroke=True, stop_check=stop_check)
        finally:
            with self.lock:
                self.canvas.end_stroke()
                self._upload_canvas_to_mujoco_tex()
        if not ok:
            return False

        # Clean vertical lift off paper
        q_hover_end, _ = self.solve_brush_ik((xn, yn, z_lift), q_seed=self.q_current)
        return self._execute_joint_path([q_hover_end], vel_scale=0.42, sim_speed=sim_speed, deposit_stroke=False, stop_check=stop_check)

    def reset_canvas_and_pose(self) -> None:
        with self.lock:
            self.canvas.reset()
            self.q_current = np.array(P7_STANDBY_JOINTS, dtype=float)
            self.g2p_opening_mm = 0.0
            self.collision_count = 0
            self.status_Phase = "idle"
            self.last_action_desc = "画布已重置，P7 处于平衡待机位"
            self._sync_mujoco_state()
            self._upload_canvas_to_mujoco_tex()

    def get_telemetry(self) -> dict[str, Any]:
        with self.lock:
            tip = self.data.site_xpos[self.site_brush_tip]
            g2p = self.data.site_xpos[self.site_g2p_tcp]
            return {
                "mode": self.mode,
                "phase": self.status_Phase,
                "action": self.last_action_desc,
                "joints_rad": [round(float(v), 4) for v in self.q_current],
                "joints_deg": [round(math.degrees(float(v)), 1) for v in self.q_current],
                "g2p_tcp_xyz": [round(float(v), 4) for v in g2p],
                "brush_tip_xyz": [round(float(v), 4) for v in tip],
                "g2p_opening_mm": round(float(self.g2p_opening_mm), 2),
                "active_color": self.canvas.active_color,
                "ink_load": round(float(self.canvas.ink_load), 3),
                "water_load": round(float(self.canvas.water_load), 3),
                "pigment_conc": round(float(self.canvas.pigment_conc), 3),
                "dirty_residue": round(float(self.canvas.dirty_residue), 3),
                "total_dips": self.canvas.total_dips,
                "total_washes": self.canvas.total_washes,
                "total_blots": self.canvas.total_blots,
                "vessel_collisions": self.collision_count,
                "bookmark": self.layout["bookmark"],
            }
