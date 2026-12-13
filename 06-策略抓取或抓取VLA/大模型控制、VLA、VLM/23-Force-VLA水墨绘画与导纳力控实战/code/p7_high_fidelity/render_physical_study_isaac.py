"""Export & Render the True Physics-Based Deformable Brush + 3D Shallow-Water Vortex Ink Wash +
Viscoelastic Capillary Sponge Study (`远山旭日·翠竹清风`) inside the User's Selected
**Walnut Carved Tea-Parlor Study (`胡桃木雕花茶室书房`, `dining_room/diningroom.usd` + `ARTVIP_WALNUT`)**
in Isaac Sim 5.1 RTX PathTracing (`steady_lighting` + `shutter.expose` + `bt709` CRF-16).

Consumes `trajectories/physical_multicolor_study.npz` (produced by `run_physical_multicolor_sim.py`)
to build binary `.usdc` stage `isaac_usd_physical_study/physical_study.usdc` featuring:
  1. `/World/DeformableBrushTuft`: Smooth time-sampled 3D sable brush tuft (`points.timeSamples` +
     `normals.timeSamples` + `BrushHairDynamic` wet-sable PBR `roughness=0.28, clearcoat=0.65`).
  2. `/World/BowlFluid/WaterSurface`: 3D shallow-water gravity-capillary wave & vortex ink plume mesh
     at `bowl_pos` with per-frame Beer-Lambert RGBA textures (`water_frames/water_XXXX.png`) driving
     both `diffuseColor` and `opacity` (`ior=1.333, roughness=0.025, clearcoat=1.0`).
  3. `/World/DeformableSponge/YellowTop`: 3D viscoelastic indented cellulose sponge (`z in [0.005, 0.022]`
     cleanly above `sponge_green_base` `[0, 0.005]`) with porous capillary textures (`SpongeLiveMat`).
  4. Four synchronized cameras (`HeroCam`, `MacroSideCam`, `TopGeminiCam`, `WristCam`) rendered to
     5 x 128-SPP milestone stills (`_main.png` 1280x720 + `_studio_quad.png` 2x2 1920x1080) and
     full 20-FPS videos (`_main.mp4` 1280x720 + `_quad_4cam.mp4` 1920x1080).

Two-mode CLI (never imports standalone `pxr` before `SimulationApp` in `--render-only` mode):
  1) Export binary `.usdc` stage + animated textures:
       CUDA_VISIBLE_DEVICES=-1 python render_physical_study_isaac.py --export-only
  2) Render 128-SPP milestone stills only or full 20-FPS videos:
       python render_physical_study_isaac.py --render-only --stills-only
       python render_physical_study_isaac.py --render-only --video-spp 20 --still-spp 128
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageFilter

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
HF_DIR = _paths.P7_HF_DIR
DEFAULT_CAD_XML = _paths.out_root("cad_venue") / "airbot_p7_cad_venue_scene.xml"
SHARED_USDC = _paths.shared_cad_usdc_path()
DEFAULT_TRAJ_NPZ = _paths.out_root("physical_study") / "physical_multicolor_study.npz"
DEFAULT_STAGE_DIR = _paths.out_root("physical_study") / "usd_stage"
DEFAULT_OUT_DIR = _paths.out_root("physical_study") / "renders"

HDRI_PATH = _paths.hdri_path()
ISAAC_ASSETS = _paths.assets_3d_root()
RSD455_USD = _paths.rsd455_usd_path()
ORBBEC_336L_USD = _paths.assets_3d_root() / "orbbec_gemini_335L.usd"

STUDY_ROOM_USD = _paths.study_room_usd_path()
ARTVIP_WALNUT = _paths.teatable_usd_path()

PIPER_SRC = _paths.P7_HF_DIR
MUJOCO_PYTHON = _paths.mujoco_python_exe()

MILESTONE_NAMES: tuple[str, ...] = (
    "1_scarlet_sun_contact",
    "2_vortex_ink_wash",
    "3_sponge_capillary_press",
    "4_sky_clouds_and_bamboo",
    "5_final_masterpiece",
)

KNOWN_SHARED_CAD_MESHES: frozenset[str] = frozenset(
    {
        "p7_base_mesh",
        "p7_link1_mesh",
        "p7_link2_mesh",
        "p7_link3_mesh",
        "p7_link4_mesh",
        "p7_link5_mesh",
        "p7_link6_mesh",
        "p7_link7_mesh",
        "p7_linkE_mesh",
        "g2_conn_mesh",
        "g2_base_mesh",
        "g2_left_mesh",
        "g2_right_mesh",
    }
)


# ======================================================================================
# 1. Video Encoding & Quad Compositing Utilities
# ======================================================================================

def encode_bt709_mp4(frames: Any, out_mp4: Path, width: int, height: int, fps: int) -> None:
    """Encode an RGB24 frame iterable into a broadcast-grade BT.709 H.264 CRF-16 MP4."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_mp4.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-map", "0:v", "-an",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-c:v", "libx264", "-preset", "fast", "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-movflags", "+faststart", str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {out_mp4}")
    tmp.replace(out_mp4)


def compose_studio_quad_1080p(
    hero_rgb: np.ndarray,
    macro_rgb: np.ndarray,
    top_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
) -> np.ndarray:
    """Compose a 2x2 1920x1080 HD studio quad (`960x540` per view):
      [ Top-Left:  Hero Study View      | Top-Right:    Macro C931 Contact & Fluid Close-Up ]
      [ Bot-Left:  Top Orbbec Gemini    | Bot-Right:    Wrist RealSense First-Person        ]
    """
    def _fit_tile(img: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(img[:, :, :3], dtype=np.uint8)
        if arr.shape[0] == 540 and arr.shape[1] == 960:
            return arr
        interp = cv2.INTER_AREA if arr.shape[1] >= 960 else cv2.INTER_LANCZOS4
        return cv2.resize(arr, (960, 540), interpolation=interp)

    quad = np.full((1080, 1920, 3), (26, 24, 22), dtype=np.uint8)
    quad[0:540, 0:960] = _fit_tile(hero_rgb)
    quad[0:540, 960:1920] = _fit_tile(macro_rgb)
    quad[540:1080, 0:960] = _fit_tile(top_rgb)
    quad[540:1080, 960:1920] = _fit_tile(wrist_rgb)
    # Crisp 2-px warm walnut studio divider crosshair
    quad[539:541, :] = (26, 24, 22)
    quad[:, 959:961] = (26, 24, 22)
    return quad


# ======================================================================================
# 2. Safe `.npz` Schema Helpers, Sponge Z-Alignment & Physics-Verified Milestones
# ======================================================================================

def _npz_get_scalar_int(z: Any, key: str, default: int) -> int:
    if key not in z.files:
        return int(default)
    return int(np.asarray(z[key]).reshape(-1)[0])


def _npz_get_scalar_float(z: Any, key: str, default: float) -> float:
    if key not in z.files:
        return float(default)
    return float(np.asarray(z[key]).reshape(-1)[0])


def _npz_get_vec3(z: Any, key: str, default: tuple[float, float, float]) -> np.ndarray:
    if key not in z.files:
        return np.array(default, dtype=np.float64)
    return np.asarray(z[key], dtype=np.float64).reshape(3).copy()


def _normalize_rgb01_seq(arr: np.ndarray, n_frames: int) -> np.ndarray:
    raw = np.asarray(arr, dtype=np.float32)
    if raw.ndim == 1 and raw.size == 3:
        raw = np.tile(raw[None, :], (n_frames, 1))
    if float(np.max(raw)) > 1.01:
        raw = raw * np.float32(1.0 / 255.0)
    return np.clip(raw, 0.0, 1.0)


def _recompute_vertex_normals_batch(verts_seq: np.ndarray, faces_flat: np.ndarray) -> np.ndarray:
    """Fast vectorized smooth area-weighted vertex normal computation across `(T, V, 3)`."""
    tris = np.asarray(faces_flat, dtype=np.int32).reshape(-1, 3)
    t_len, n_verts, _ = verts_seq.shape
    v0 = verts_seq[:, tris[:, 0], :]
    v1 = verts_seq[:, tris[:, 1], :]
    v2 = verts_seq[:, tris[:, 2], :]
    fn = np.cross(v1 - v0, v2 - v0)  # (T, F, 3)

    norms = np.zeros((t_len, n_verts, 3), dtype=np.float32)
    for corner in range(3):
        idx = tris[:, corner]
        for t_i in range(t_len):
            np.add.at(norms[t_i], idx, fn[t_i])
    lengths = np.linalg.norm(norms, axis=2, keepdims=True)
    bad = lengths[:, :, 0] < 1e-12
    norms = norms / np.maximum(lengths, np.float32(1e-12))
    if np.any(bad):
        norms[bad] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return norms.astype(np.float32)


def align_sponge_mesh_above_green_base(
    sponge_verts: np.ndarray,
    sponge_norms: np.ndarray,
    sponge_faces: np.ndarray,
    sponge_pos: np.ndarray,
    sponge_yaw_deg: float,
    green_top_z: float = 0.005,
    sponge_top_z: float = 0.022,
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure `sponge_verts` is in `/World/DeformableSponge` local coordinates AND spans
    `z in [0.005, 0.022]` cleanly above `sponge_green_base` `[0.0, 0.005]` with zero overlap,
    while preserving 100% of the physical viscoelastic top-surface indentation depth!
    """
    verts = np.asarray(sponge_verts, dtype=np.float32).copy()
    norms = np.asarray(sponge_norms, dtype=np.float32).copy()

    # If vertices were accidentally saved in world coordinates, inverse-transform to local sponge frame:
    mean_xy = verts[0, :, :2].mean(axis=0)
    if float(np.linalg.norm(mean_xy - sponge_pos[:2])) < 0.025 and float( np.linalg.norm(sponge_pos[:2]) ) > 0.05:
        ang = math.radians(float(sponge_yaw_deg))
        ca, sa = np.float32(math.cos(ang)), np.float32(math.sin(ang))
        dx = verts[:, :, 0] - np.float32(sponge_pos[0])
        dy = verts[:, :, 1] - np.float32(sponge_pos[1])
        verts[:, :, 0] = ca * dx + sa * dy
        verts[:, :, 1] = -sa * dx + ca * dy
        verts[:, :, 2] = verts[:, :, 2] - np.float32(sponge_pos[2])
        nx, ny = norms[:, :, 0].copy(), norms[:, :, 1].copy()
        norms[:, :, 0] = ca * nx + sa * ny
        norms[:, :, 1] = -sa * nx + ca * ny

    z_min = float(verts[:, :, 2].min())
    if z_min >= green_top_z - 0.0004:
        return verts, norms

    # Undeformed rest height per vertex (indentation only depresses Z downward):
    z_rest_v = verts[:, :, 2].max(axis=0)
    z_rest_min = float(z_rest_v.min())
    z_rest_max = max(float(z_rest_v.max()), sponge_top_z)
    dent_tv = np.maximum(np.float32(0.0), z_rest_v[None, :] - verts[:, :, 2])

    span_old = max(z_rest_max - z_rest_min, 1e-6)
    span_new = max(sponge_top_z - green_top_z, 1e-4)
    z_rest_mapped = np.float32(green_top_z) + (z_rest_v - np.float32(z_rest_min)) * np.float32(span_new / span_old)

    # Preserve 100% of top-surface viscoelastic dent while keeping bottom strictly flush at `z = 0.005`:
    h_frac = np.clip((z_rest_mapped - np.float32(green_top_z)) / np.float32(span_new), np.float32(0.0), np.float32(1.0))
    z_new = np.maximum(np.float32(green_top_z), z_rest_mapped[None, :] - dent_tv * np.where(h_frac[None, :] > 0.96, 1.0, h_frac[None, :]))
    verts[:, :, 2] = z_new.astype(np.float32)
    norms = _recompute_vertex_normals_batch(verts, sponge_faces)
    return verts, norms


def align_water_mesh_to_bowl_local(
    water_verts: np.ndarray,
    bowl_pos: np.ndarray,
) -> np.ndarray:
    """Ensure `water_verts` is expressed in `/World/BowlFluid` local coordinates around `(0, 0)`."""
    verts = np.asarray(water_verts, dtype=np.float32).copy()
    mean_xy = verts[0, :, :2].mean(axis=0)
    if float(np.linalg.norm(mean_xy - bowl_pos[:2])) < 0.030 and float(np.linalg.norm(bowl_pos[:2])) > 0.08:
        verts[:, :, 0] -= np.float32(bowl_pos[0])
        verts[:, :, 1] -= np.float32(bowl_pos[1])
        verts[:, :, 2] -= np.float32(bowl_pos[2])
    return verts


def select_physical_milestones(
    phases: list[str],
    tuft_verts: np.ndarray,
    water_verts_local: np.ndarray,
    water_rgba: np.ndarray,
    sponge_verts_local: np.ndarray,
    bowl_pos: np.ndarray,
) -> list[int]:
    """Select the 5 canonical milestone frames using both phase semantics AND true physical signals
    (paper contact + bristle bend, submerged bowl wave + ink plume, viscoelastic sponge dent):
      0: `1_scarlet_sun_contact`
      1: `2_vortex_ink_wash`
      2: `3_sponge_capillary_press`
      3: `4_sky_clouds_and_bamboo`
      4: `5_final_masterpiece`
    """
    n_frames = len(phases)
    if n_frames <= 1:
        return [0, 0, 0, 0, 0]

    low_phases = [p.lower() for p in phases]
    non_paint_words = ("dip", "wash", "swirl", "rinse", "sponge", "blot", "lift", "travel", "approach", "return", "home", "settle")

    tuft_min_z = tuft_verts[:, :, 2].min(axis=1)
    tuft_tip_xy = tuft_verts[:, -1, :2]
    tuft_bend_xy = np.linalg.norm(tuft_verts[:, -1, :2] - tuft_verts[:, 0, :2], axis=1)

    in_bm_xy = (
        (tuft_tip_xy[:, 0] >= 0.240)
        & (tuft_tip_xy[:, 0] <= 0.435)
        & (tuft_tip_xy[:, 1] >= 0.005)
        & (tuft_tip_xy[:, 1] <= 0.085)
    )
    on_paper = in_bm_xy & (tuft_min_z <= 0.0068)

    # 1. `1_scarlet_sun_contact`: brush physically pressed & bent on paper painting the Scarlet/Vermilion Sun
    sun_kw = ("scarlet", "sun", "vermilion", "crimson", "solar", "旭日", "红日", "朱砂")
    sun_cands = [
        i for i, lp in enumerate(low_phases)
        if any(k in lp for k in sun_kw) and not any(bad in lp for bad in non_paint_words) and on_paper[i]
    ]
    if not sun_cands:
        sun_cands = [i for i, lp in enumerate(low_phases) if any(k in lp for k in sun_kw) and on_paper[i]]
    if not sun_cands:
        early_paper = np.flatnonzero(on_paper[: max(2, int(n_frames * 0.45))]).tolist()
        sun_cands = early_paper if early_paper else [max(0, n_frames // 8)]
    # Pick frame in middle-to-peak bend region of the sun stroke so both red ink & bent tuft are clear:
    sun_sub = sun_cands[len(sun_cands) // 3 : max(len(sun_cands) // 3 + 1, (3 * len(sun_cands)) // 4)]
    m1_sun = int(max(sun_sub, key=lambda idx: float(tuft_bend_xy[idx])))

    # 2. `2_vortex_ink_wash`: brush submerged in water bowl with strong 3D ripples & swirling ink cloud
    wave_ptp = np.ptp(water_verts_local[:, :, 2], axis=1)
    ink_alpha = water_rgba[:, :, :, 3].mean(axis=(1, 2)).astype(np.float32) / 255.0
    dist_bowl = np.linalg.norm(tuft_tip_xy - bowl_pos[None, :2], axis=1)
    in_water = (dist_bowl < 0.062) & (tuft_min_z < float(bowl_pos[2]) + 0.036)
    wash_kw = ("wash", "swirl", "rinse", "vortex", "bowl", "洗")
    wash_cands = [i for i in range(n_frames) if in_water[i] and any(k in low_phases[i] for k in wash_kw)]
    if not wash_cands:
        wash_cands = np.flatnonzero(in_water).tolist()
    if not wash_cands:
        wash_cands = [i for i, lp in enumerate(low_phases) if any(k in lp for k in wash_kw)] or [n_frames // 3]
    m2_wash = int(max(wash_cands, key=lambda idx: float(wave_ptp[idx]) * (0.45 + float(ink_alpha[idx]))))

    # 3. `3_sponge_capillary_press`: brush physically indenting the viscoelastic yellow sponge
    sp_rest_z = sponge_verts_local[:, :, 2].max(axis=0)
    sp_dent = (sp_rest_z[None, :] - sponge_verts_local[:, :, 2]).max(axis=1)
    sp_kw = ("sponge", "blot", "capillary", "dab", "吸", "海绵")
    sp_cands = [i for i in range(n_frames) if sp_dent[i] > 0.0005 and any(k in low_phases[i] for k in sp_kw)]
    if not sp_cands:
        sp_cands = np.flatnonzero(sp_dent > 0.0005).tolist()
    if not sp_cands:
        sp_cands = [i for i, lp in enumerate(low_phases) if any(k in lp for k in sp_kw)] or [n_frames // 2]
    # Prefer strong indentation later in trajectory when multi-color capillary blot rings have accumulated:
    max_dent = max(float(sp_dent[idx]) for idx in sp_cands)
    strong_sp = [idx for idx in sp_cands if float(sp_dent[idx]) >= 0.80 * max_dent]
    m3_sponge = int(strong_sp[(2 * len(strong_sp)) // 3]) if strong_sp else int(sp_cands[len(sp_cands) // 2])

    # 4. `4_sky_clouds_and_bamboo`: late-stage bamboo / sky-cloud painting stroke with active bristle bend
    bam_kw = ("bamboo", "stalk", "internode", "leaf", "leaves", "emerald", "翠竹", "竹")
    sky_kw = ("cloud", "sky", "mist", "indigo", "cyan", "mountain", "云", "山")
    bam_cands = [
        i for i in range(int(n_frames * 0.45), n_frames - 1)
        if on_paper[i]
        and any(k in low_phases[i] for k in bam_kw)
        and not any(bad in low_phases[i] for bad in non_paint_words)
    ]
    if not bam_cands:
        bam_cands = [
            i for i in range(int(n_frames * 0.35), n_frames - 1)
            if on_paper[i] and any(k in low_phases[i] for k in (*bam_kw, *sky_kw))
        ]
    if not bam_cands:
        late_paper = [i for i in range(int(n_frames * 0.55), n_frames - 1) if on_paper[i]]
        bam_cands = late_paper if late_paper else [int(n_frames * 0.75)]
    bam_mid = bam_cands[len(bam_cands) // 2 : max(len(bam_cands) // 2 + 1, (4 * len(bam_cands)) // 5)]
    m4_bamboo = int(max(bam_mid, key=lambda idx: float(tuft_bend_xy[idx])))

    # 5. `5_final_masterpiece`: completed painting on final frame
    m5_final = int(n_frames - 1)
    return [m1_sun, m2_wash, m3_sponge, m4_bamboo, m5_final]


# ======================================================================================
# 3. MuJoCo Subprocess FK Extraction (Skipping Replaced Rigid/Segmented Geoms)
# ======================================================================================

def compute_animated_fk_via_mujoco(npz_path: Path, cad_xml_path: Path) -> dict[str, Any]:
    """Run MuJoCo FK in subprocess to extract all rigid CAD/workstation geom & camera poses,
    skipping replaced rigid/segmented geoms while keeping `sponge_green_base`.
    """
    fd, tmp_name = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    tmp_json = Path(tmp_name)

    code = f"""
import json, math, sys
from pathlib import Path
import mujoco as mj
import numpy as np

sys.path.insert(0, {str(HF_DIR)!r})
try:
    from flexible_brush_physics import (
        BRUSH_SKIP_USD_GEOM_NAMES,
        compute_deformable_tuft_mesh,
        get_bristle_chain_world_state,
    )
except Exception:
    BRUSH_SKIP_USD_GEOM_NAMES = ('brush_bristles', 'brush_hair_root_collar')
    compute_deformable_tuft_mesh = None
    get_bristle_chain_world_state = None

z = np.load({str(npz_path)!r}, allow_pickle=True)
xml_override = None
for k_xml in ('xml_path', 'scene_xml_path'):
    if k_xml in z.files:
        cand = Path(str(np.asarray(z[k_xml]).reshape(-1)[0]))
        if cand.exists():
            xml_override = cand
            break

if 'scene_xml' in z.files or 'xml_str' in z.files:
    key_s = 'scene_xml' if 'scene_xml' in z.files else 'xml_str'
    xml_text = str(np.asarray(z[key_s]).reshape(-1)[0])
    import os as _os
    _cwd = _os.getcwd()
    _os.chdir({str(HF_DIR)!r})
    try:
        m = mj.MjModel.from_xml_string(xml_text)
    finally:
        _os.chdir(_cwd)
else:
    m = mj.MjModel.from_xml_path(str(xml_override or Path({str(cad_xml_path)!r})))

d = mj.MjData(m)
qpos_seq = np.asarray(z['qpos'], dtype=np.float64)

wb_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'silver_wash_basin')
sp_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'yellow_sponge')
bm_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'bookmark_paper')
pal_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'palette_2x6_box')

if 'bowl_pos' in z.files and wb_bid >= 0:
    m.body_pos[wb_bid] = np.asarray(z['bowl_pos'], dtype=np.float64).reshape(3)
if 'sponge_pos' in z.files and sp_bid >= 0:
    m.body_pos[sp_bid] = np.asarray(z['sponge_pos'], dtype=np.float64).reshape(3)
if 'sponge_yaw_deg' in z.files and sp_bid >= 0:
    ang = math.radians(float(np.asarray(z['sponge_yaw_deg']).reshape(-1)[0])) * 0.5
    m.body_quat[sp_bid] = [math.cos(ang), 0.0, 0.0, math.sin(ang)]

skip_names = {{
    'venue_table',
    'rs_cam_body',
    'rs_cam_glass',
    'orbbec_336l_housing',
    'orbbec_336l_glass',
    'basin_water',
    'sponge_pad',
    'brush_bristles',
    'brush_hair_root_collar',
    *(f'bristle_seg_{{k}}_geom' for k in range(16)),
    *BRUSH_SKIP_USD_GEOM_NAMES,
}}
known_cad = {sorted(KNOWN_SHARED_CAD_MESHES)!r}

geoms_meta = []
mesh_inv = {{}}
extra_meshes = {{}}
for g in range(m.ngeom):
    gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or f'geom_{{g}}'
    if gname in skip_names or m.geom_rgba[g, 3] <= 0.02:
        continue
    gtype = int(m.geom_type[g])
    mname = ''
    if gtype == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[g])
        mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MESH, mid) or f'mesh_{{mid}}'
        if mname in known_cad:
            Rm = np.zeros(9)
            mj.mju_quat2Mat(Rm, m.mesh_quat[mid])
            mesh_inv[g] = (m.mesh_pos[mid].copy(), Rm.reshape(3, 3).copy())
        elif mname not in extra_meshes:
            va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
            extra_meshes[mname] = {{
                'verts': m.mesh_vert[va : va + vn].astype(np.float32).tolist(),
                'faces': m.mesh_face[fa : fa + fn].reshape(-1).astype(np.int32).tolist(),
            }}
    mat_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, int(m.geom_matid[g])) if m.geom_matid[g] >= 0 else ''
    geoms_meta.append([g, gname, gtype, m.geom_size[g].tolist(), m.geom_rgba[g].tolist(), mname, mat_name])

g_pos = {{str(g): [] for g, *_ in geoms_meta}}
g_rot = {{str(g): [] for g, *_ in geoms_meta}}
flange_pos, flange_rot = [], []
wrist_pos, wrist_rot, wrist_raw_pos = [], [], []

fl_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'tool_flange')
w_cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, 'wrist_rgbd_cam')
if w_cid < 0:
    w_cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, 'gemini_336l_wrist')
t_cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, 'gemini_336l_top')

need_fallback_tuft = ('tuft_verts' not in z.files) and (compute_deformable_tuft_mesh is not None)
fb_tuft_verts, fb_tuft_norms = [], []
fb_tuft_faces, fb_tuft_counts = None, None

has_bm_seq = ('bm_pos' in z.files) and ('bm_quat' in z.files) and (bm_bid >= 0)
has_pal_seq = ('pal_pos' in z.files) and ('pal_quat' in z.files) and (pal_bid >= 0)

for f in range(len(qpos_seq)):
    if has_bm_seq:
        m.body_pos[bm_bid] = z['bm_pos'][f]
        m.body_quat[bm_bid] = z['bm_quat'][f]
    if has_pal_seq:
        m.body_pos[pal_bid] = z['pal_pos'][f]
        m.body_quat[pal_bid] = z['pal_quat'][f]
    d.qpos[:] = 0.0
    nq_copy = min(int(m.nq), int(len(qpos_seq[f])))
    d.qpos[:nq_copy] = qpos_seq[f][:nq_copy]
    mj.mj_forward(m, d)
    for g, *_ in geoms_meta:
        gp = d.geom_xpos[g].copy()
        gR = d.geom_xmat[g].reshape(3, 3).copy()
        if g in mesh_inv:
            mp, mR = mesh_inv[g]
            R_raw = gR @ mR.T
            gp, gR = gp - R_raw @ mp, R_raw
        g_pos[str(g)].append(gp.tolist())
        g_rot[str(g)].append(gR.tolist())
    flange_pos.append(d.xpos[fl_bid].tolist())
    flange_rot.append(d.xmat[fl_bid].reshape(3, 3).tolist())
    w_r = d.cam_xmat[w_cid].reshape(3, 3).copy()
    w_p = d.cam_xpos[w_cid].copy()
    wrist_raw_pos.append(w_p.tolist())
    wrist_pos.append((w_p - 0.018 * w_r[:, 2]).tolist())
    wrist_rot.append(w_r.tolist())

    if need_fallback_tuft:
        try:
            s_pts, s_axes = get_bristle_chain_world_state(m, d)
        except Exception:
            b_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'brush_body')
            b_pos = d.xpos[b_bid].copy()
            b_ax = d.xmat[b_bid].reshape(3, 3)[:, 0].copy()
            s_pts = np.stack([b_pos + b_ax * 0.056, b_pos + b_ax * 0.0785], axis=0)
            s_axes = np.stack([b_ax, b_ax], axis=0)
        tv, tn, tf, tc = compute_deformable_tuft_mesh(s_pts, s_axes, contact_pressure=0.0)
        fb_tuft_verts.append(tv.tolist())
        fb_tuft_norms.append(tn.tolist())
        if fb_tuft_faces is None:
            fb_tuft_faces = tf.tolist()
            fb_tuft_counts = tc.tolist()

t_r = d.cam_xmat[t_cid].reshape(3, 3).copy()
t_p = d.cam_xpos[t_cid].copy()

default_bowl_pos = d.xpos[wb_bid].tolist() if wb_bid >= 0 else [0.415, -0.205, 0.0]
default_sponge_pos = d.xpos[sp_bid].tolist() if sp_bid >= 0 else [0.290, -0.135, 0.0]
if sp_bid >= 0:
    q_sp = m.body_quat[sp_bid]
    default_sponge_yaw = math.degrees(2.0 * math.atan2(float(q_sp[3]), float(q_sp[0])))
else:
    default_sponge_yaw = 14.0

out_payload = {{
    'geoms_meta': geoms_meta,
    'extra_meshes': extra_meshes,
    'g_pos': g_pos,
    'g_rot': g_rot,
    'flange_pos': flange_pos,
    'flange_rot': flange_rot,
    'wrist_pos': wrist_pos,
    'wrist_rot': wrist_rot,
    'wrist_raw_pos': wrist_raw_pos,
    'top_pos': (t_p - 0.010 * t_r[:, 2]).tolist(),
    'top_rot': t_r.tolist(),
    'default_bowl_pos': default_bowl_pos,
    'default_sponge_pos': default_sponge_pos,
    'default_sponge_yaw': default_sponge_yaw,
}}
if need_fallback_tuft and fb_tuft_faces is not None:
    out_payload['fb_tuft'] = {{
        'verts': fb_tuft_verts,
        'norms': fb_tuft_norms,
        'faces': fb_tuft_faces,
        'counts': fb_tuft_counts,
    }}

with open({str(tmp_json)!r}, 'w', encoding='utf-8') as fout:
    json.dump(out_payload, fout)
"""
    py_exe = str(MUJOCO_PYTHON) if MUJOCO_PYTHON.exists() else sys.executable
    try:
        subprocess.run([py_exe, "-c", code], check=True)
        raw = json.loads(tmp_json.read_text(encoding="utf-8"))
    finally:
        tmp_json.unlink(missing_ok=True)
    return raw


# ======================================================================================
# 4. Binary `.usdc` Stage Exporter (3 Deformable Physics Meshes + 4 Study Cameras)
# ======================================================================================

def _to_vt_int_array(arr: np.ndarray) -> Any:
    from pxr import Vt

    c = np.ascontiguousarray(arr, dtype=np.int32).reshape(-1)
    if hasattr(Vt.IntArray, "FromNumpy"):
        try:
            return Vt.IntArray.FromNumpy(c)
        except Exception:
            pass
    return Vt.IntArray(c.tolist())


def _to_vt_vec3f_array(arr: np.ndarray) -> Any:
    from pxr import Gf, Vt

    c = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 3)
    if hasattr(Vt.Vec3fArray, "FromNumpy"):
        try:
            return Vt.Vec3fArray.FromNumpy(c)
        except Exception:
            pass
    return Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in c])


def _to_vt_vec2f_array(arr: np.ndarray) -> Any:
    from pxr import Gf, Vt

    c = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 2)
    if hasattr(Vt.Vec2fArray, "FromNumpy"):
        try:
            return Vt.Vec2fArray.FromNumpy(c)
        except Exception:
            pass
    return Vt.Vec2fArray([Gf.Vec2f(float(p[0]), float(p[1])) for p in c])


def _author_time_sampled_deformable_mesh(
    stage: Any,
    prim_path: str,
    verts_seq: np.ndarray,
    norms_seq: np.ndarray,
    faces_flat: np.ndarray,
    counts_flat: np.ndarray,
    uvs: np.ndarray | None = None,
    material: Any = None,
    double_sided: bool = True,
) -> Any:
    """Author a high-speed binary `.usdc` `UsdGeom.Mesh` with static topology, optional vertex `st`
    UVs, per-frame `points.timeSamples` + `normals.timeSamples` (`vertex` interpolation), and union `extent`.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(bool(double_sided))

    mesh.CreateFaceVertexIndicesAttr(_to_vt_int_array(faces_flat))
    mesh.CreateFaceVertexCountsAttr(_to_vt_int_array(counts_flat))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    if uvs is not None:
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(_to_vt_vec2f_array(uvs))

    pts_attr = mesh.CreatePointsAttr()
    nrm_attr = mesh.CreateNormalsAttr()

    n_frames = len(verts_seq)
    if n_frames > 0:
        pts_attr.Set(_to_vt_vec3f_array(verts_seq[0]))
        nrm_attr.Set(_to_vt_vec3f_array(norms_seq[0]))
        for fi in range(n_frames):
            tc = Usd.TimeCode(fi)
            pts_attr.Set(_to_vt_vec3f_array(verts_seq[fi]), tc)
            nrm_attr.Set(_to_vt_vec3f_array(norms_seq[fi]), tc)

        vmin = (verts_seq.min(axis=(0, 1)) - 0.004).tolist()
        vmax = (verts_seq.max(axis=(0, 1)) + 0.004).tolist()
        mesh.CreateExtentAttr([Gf.Vec3f(*[float(x) for x in vmin]), Gf.Vec3f(*[float(x) for x in vmax])])

    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    return mesh


def export_physical_study_usdc(
    stage_dir: Path = DEFAULT_STAGE_DIR,
    npz_path: Path = DEFAULT_TRAJ_NPZ,
    cad_xml_path: Path = DEFAULT_CAD_XML,
) -> Path:
    """Build `isaac_usd_physical_study/physical_study.usdc` from `physical_multicolor_study.npz`."""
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
    from fluid_wash_sim import BowlFluidSimulator, SpongePhysicsState, build_sponge_mesh_topology

    t_exp0 = time.monotonic()
    if not npz_path.exists():
        raise FileNotFoundError(f"Trajectory NPZ not found: {npz_path}")

    shared_usdc = build_shared_cad_usdc(SHARED_USDC)
    stage_dir.mkdir(parents=True, exist_ok=True)
    fan_png, _ = _make_procedural_textures(stage_dir / "textures")

    fk = compute_animated_fk_via_mujoco(npz_path, cad_xml_path)
    z = np.load(npz_path, allow_pickle=True)

    canvas_seq = np.asarray(z["canvas_rgb"], dtype=np.uint8)
    n_frames = len(canvas_seq)
    fps = _npz_get_scalar_int(z, "fps", 20)
    phases = [str(x) for x in z["phases"]] if "phases" in z.files else ["paint"] * n_frames

    bowl_pos = _npz_get_vec3(z, "bowl_pos", tuple(fk["default_bowl_pos"]))
    sponge_pos = _npz_get_vec3(z, "sponge_pos", tuple(fk["default_sponge_pos"]))
    sponge_yaw_deg = _npz_get_scalar_float(z, "sponge_yaw_deg", float(fk["default_sponge_yaw"]))

    bristle_seq = (
        _normalize_rgb01_seq(z["bristle_rgb"], n_frames)
        if "bristle_rgb" in z.files
        else np.tile(np.array([[0.18, 0.13, 0.10]], dtype=np.float32), (n_frames, 1))
    )

    # ---- A. Unpack Deformable Sable Brush Tuft (`(T, V_t, 3)`) ----
    if "tuft_verts" in z.files:
        tuft_verts = np.asarray(z["tuft_verts"], dtype=np.float32)
        tuft_faces = np.asarray(z["tuft_faces"], dtype=np.int32)
        if tuft_faces.ndim == 3:
            tuft_faces = tuft_faces[0]
        tuft_faces = tuft_faces.reshape(-1)
        if "tuft_counts" in z.files:
            tc_raw = np.asarray(z["tuft_counts"], dtype=np.int32)
            tuft_counts = (tc_raw[0] if tc_raw.ndim > 1 else tc_raw).reshape(-1)
        else:
            tuft_counts = np.full(len(tuft_faces) // 3, 3, dtype=np.int32)
        tuft_norms = (
            np.asarray(z["tuft_norms"], dtype=np.float32)
            if "tuft_norms" in z.files
            else _recompute_vertex_normals_batch(tuft_verts, tuft_faces)
        )
    elif "fb_tuft" in fk:
        fb = fk["fb_tuft"]
        tuft_verts = np.asarray(fb["verts"], dtype=np.float32)
        tuft_norms = np.asarray(fb["norms"], dtype=np.float32)
        tuft_faces = np.asarray(fb["faces"], dtype=np.int32).reshape(-1)
        tuft_counts = np.asarray(fb["counts"], dtype=np.int32).reshape(-1)
    else:
        raise KeyError("`tuft_verts` missing from NPZ and fallback tuft synthesis unavailable")

    # ---- B. Unpack 3D Shallow-Water Wave & Vortex Ink Plume Mesh + RGBA Textures ----
    if "water_verts" in z.files:
        water_verts_raw = np.asarray(z["water_verts"], dtype=np.float32)
        w_uv_raw = np.asarray(z["water_uvs"], dtype=np.float32)
        water_uvs = w_uv_raw[0] if w_uv_raw.ndim == 3 else w_uv_raw
        wf_raw = np.asarray(z["water_faces"], dtype=np.int32)
        water_faces = (wf_raw[0] if wf_raw.ndim == 3 else wf_raw).reshape(-1)
        if "water_counts" in z.files:
            wc_raw = np.asarray(z["water_counts"], dtype=np.int32)
            water_counts = (wc_raw[0] if wc_raw.ndim > 1 else wc_raw).reshape(-1)
        else:
            water_counts = np.full(len(water_faces) // 3, 3, dtype=np.int32)
        water_norms = (
            np.asarray(z["water_norms"], dtype=np.float32)
            if "water_norms" in z.files
            else _recompute_vertex_normals_batch(water_verts_raw, water_faces)
        )
    else:
        sim_fb = BowlFluidSimulator()
        _, water_uvs, water_faces, water_counts = sim_fb.build_water_mesh_topology()
        wv0, wn0 = sim_fb.sample_water_mesh_state()
        water_verts_raw = np.tile(wv0[None, :, :], (n_frames, 1, 1))
        water_norms = np.tile(wn0[None, :, :], (n_frames, 1, 1))

    water_verts = align_water_mesh_to_bowl_local(water_verts_raw, bowl_pos)

    if "water_rgba" in z.files:
        w_rgba_raw = np.asarray(z["water_rgba"])
        if w_rgba_raw.ndim == 2 and w_rgba_raw.shape[1] == 4:
            # Scalar RGBA fallback -> expand to 256x256 RGBA texture
            rgba_f = np.clip(w_rgba_raw, 0.0, 1.0)
            water_rgba = np.broadcast_to(
                (rgba_f[:, None, None, :] * 255.0 + 0.5).astype(np.uint8),
                (n_frames, 256, 256, 4),
            ).copy()
        elif w_rgba_raw.dtype != np.uint8:
            scale_w = 255.0 if float(w_rgba_raw.max()) <= 1.01 else 1.0
            water_rgba = np.clip(w_rgba_raw * scale_w + 0.5, 0.0, 255.0).astype(np.uint8)
        else:
            water_rgba = w_rgba_raw
    else:
        sim_fb = BowlFluidSimulator()
        w_tex0 = sim_fb.render_water_rgba_texture(size=256, flip_y=True)
        water_rgba = np.tile(w_tex0[None, :, :, :], (n_frames, 1, 1, 1))

    # ---- C. Unpack 3D Viscoelastic Deformable Yellow Sponge (`z in [0.005, 0.022]`) ----
    if "sponge_verts" in z.files:
        sp_verts_raw = np.asarray(z["sponge_verts"], dtype=np.float32)
        s_uv_raw = np.asarray(z["sponge_uvs"], dtype=np.float32)
        sponge_uvs = s_uv_raw[0] if s_uv_raw.ndim == 3 else s_uv_raw
        sf_raw = np.asarray(z["sponge_faces"], dtype=np.int32)
        sponge_faces = (sf_raw[0] if sf_raw.ndim == 3 else sf_raw).reshape(-1)
        if "sponge_counts" in z.files:
            sc_raw = np.asarray(z["sponge_counts"], dtype=np.int32)
            sponge_counts = (sc_raw[0] if sc_raw.ndim > 1 else sc_raw).reshape(-1)
        else:
            sponge_counts = np.full(len(sponge_faces) // 3, 3, dtype=np.int32)
        sp_norms_raw = (
            np.asarray(z["sponge_norms"], dtype=np.float32)
            if "sponge_norms" in z.files
            else _recompute_vertex_normals_batch(sp_verts_raw, sponge_faces)
        )
    else:
        sp_fb = SpongePhysicsState()
        _, sponge_uvs, sponge_faces, sponge_counts = sp_fb.build_sponge_mesh_topology()
        sv0, sn0 = sp_fb.sample_sponge_mesh_state()
        sp_verts_raw = np.tile(sv0[None, :, :], (n_frames, 1, 1))
        sp_norms_raw = np.tile(sn0[None, :, :], (n_frames, 1, 1))

    sponge_verts, sponge_norms = align_sponge_mesh_above_green_base(
        sp_verts_raw,
        sp_norms_raw,
        sponge_faces,
        sponge_pos=sponge_pos,
        sponge_yaw_deg=sponge_yaw_deg,
        green_top_z=0.005,
        sponge_top_z=0.022,
    )

    if "sponge_rgb" in z.files:
        sp_rgb_raw = np.asarray(z["sponge_rgb"])
        if sp_rgb_raw.dtype != np.uint8:
            scale_s = 255.0 if float(sp_rgb_raw.max()) <= 1.01 else 1.0
            sponge_rgb_seq = np.clip(sp_rgb_raw * scale_s + 0.5, 0.0, 255.0).astype(np.uint8)
        else:
            sponge_rgb_seq = sp_rgb_raw
        if sponge_rgb_seq.ndim == 3:
            sponge_rgb_seq = np.tile(sponge_rgb_seq[None, :, :, :], (n_frames, 1, 1, 1))
    elif "sponge_final_rgb" in z.files:
        sp0 = np.asarray(z["sponge_final_rgb"], dtype=np.uint8)
        sponge_rgb_seq = np.tile(sp0[None, :, :, :], (n_frames, 1, 1, 1))
    else:
        sp_fb = SpongePhysicsState()
        sp0 = sp_fb.render_sponge_rgb_texture(size=256, flip_y=True)
        sponge_rgb_seq = np.tile(sp0[None, :, :, :], (n_frames, 1, 1, 1))

    # ---- Write Animated PNG Texture Sequences (Canvas, Water RGBA, Sponge RGB) ----
    png_fast = [cv2.IMWRITE_PNG_COMPRESSION, 1]

    # 1) Bookmark canvas frames (deduplicated during travel/wash frames while setting every timeSample)
    c_dir = stage_dir / "canvas_frames"
    c_dir.mkdir(parents=True, exist_ok=True)
    canvas_rels: list[str] = []
    last_canvas_idx = -1
    for f in range(n_frames):
        if last_canvas_idx < 0 or f == n_frames - 1 or not np.array_equal(canvas_seq[f], canvas_seq[last_canvas_idx]):
            rel = f"canvas_frames/frame_{f:04d}.png"
            flipped_bgr = cv2.cvtColor(np.ascontiguousarray(canvas_seq[f][::-1, ::-1]), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(stage_dir / rel), flipped_bgr, png_fast)
            last_canvas_idx = f
        else:
            rel = f"canvas_frames/frame_{last_canvas_idx:04d}.png"
        canvas_rels.append(rel)

    # 2) Per-frame Beer-Lambert RGBA Water textures (`water_frames/water_0000.png` ..)
    w_dir = stage_dir / "water_frames"
    w_dir.mkdir(parents=True, exist_ok=True)
    water_rels: list[str] = []
    for f in range(n_frames):
        rel = f"water_frames/water_{f:04d}.png"
        bgra = cv2.cvtColor(np.ascontiguousarray(water_rgba[f], dtype=np.uint8), cv2.COLOR_RGBA2BGRA)
        cv2.imwrite(str(stage_dir / rel), bgra, png_fast)
        water_rels.append(rel)

    # 3) Sponge capillary RGB textures (`sponge_frames/sponge_0000.png` ..; saved every 4th or changed frame)
    s_dir = stage_dir / "sponge_frames"
    s_dir.mkdir(parents=True, exist_ok=True)
    sponge_rels: list[str] = []
    last_sp_idx = -1
    for f in range(n_frames):
        changed = (
            last_sp_idx < 0
            or f == n_frames - 1
            or (f % 4 == 0 and not np.array_equal(sponge_rgb_seq[f], sponge_rgb_seq[last_sp_idx]))
            or int(np.max(np.abs(sponge_rgb_seq[f].astype(np.int16) - sponge_rgb_seq[last_sp_idx].astype(np.int16)))) >= 2
        )
        if changed:
            rel = f"sponge_frames/sponge_{f:04d}.png"
            sp_bgr = cv2.cvtColor(np.ascontiguousarray(sponge_rgb_seq[f], dtype=np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(stage_dir / rel), sp_bgr, png_fast)
            last_sp_idx = f
        else:
            rel = f"sponge_frames/sponge_{last_sp_idx:04d}.png"
        sponge_rels.append(rel)

    # Display bookmarks static UV texture
    disp_src = HF_DIR / "display_bamboo_bookmark.png"
    d_bgr = cv2.imread(str(disp_src))
    if d_bgr is None:
        from build_p7_cad_venue_scene import paint_healing_bamboo_canvas
        tmp_disp = stage_dir / "textures/display_fallback.png"
        paint_healing_bamboo_canvas(tmp_disp, variant=1)
        d_bgr = cv2.imread(str(tmp_disp))
    cv2.imwrite(str(stage_dir / "disp_uv.png"), np.ascontiguousarray(d_bgr[::-1, ::-1]), png_fast)

    # ---- Select Physics-Verified 5 Milestone Frames ----
    milestones = select_physical_milestones(
        phases=phases,
        tuft_verts=tuft_verts,
        water_verts_local=water_verts,
        water_rgba=water_rgba,
        sponge_verts_local=sponge_verts,
        bowl_pos=bowl_pos,
    )
    milestone_payload = {
        "frames": milestones,
        "names": list(MILESTONE_NAMES),
        "details": [
            {
                "name": m_name,
                "frame": int(mf),
                "phase": phases[int(mf)],
                "tuft_min_z_mm": round(float(tuft_verts[int(mf), :, 2].min()) * 1000.0, 2),
                "wave_ptp_mm": round(float(np.ptp(water_verts[int(mf), :, 2])) * 1000.0, 2),
                "sponge_min_z_mm": round(float(sponge_verts[int(mf), :, 2].min()) * 1000.0, 2),
            }
            for m_name, mf in zip(MILESTONE_NAMES, milestones)
        ],
    }
    (stage_dir / "milestones.json").write_text(json.dumps(milestone_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- Author Binary `.usdc` Stage ----
    out_usdc = stage_dir / "physical_study.usdc"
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

    # ---- Physically Restrained Studio PBR Materials ----
    mat_p7 = _define_pbr_mat(stage, "/World/Materials/P7AnodizedBlack", (0.048, 0.050, 0.056), rough=0.38, metal=0.42, clearcoat=0.12)
    mat_g2 = _define_pbr_mat(stage, "/World/Materials/G2AnodizedBlack", (0.038, 0.040, 0.045), rough=0.35, metal=0.46, clearcoat=0.12)
    mat_bolt = _define_pbr_mat(stage, "/World/Materials/StainlessBolt", (0.58, 0.60, 0.63), rough=0.20, metal=0.88)
    mat_bowl = _define_pbr_mat(stage, "/World/Materials/StainlessBowl", (0.64, 0.66, 0.69), rough=0.13, metal=0.92, clearcoat=0.38)
    mat_saucer = _define_pbr_mat(stage, "/World/Materials/SaucerDark", (0.045, 0.046, 0.050), rough=0.50, metal=0.08)
    mat_porcelain = _define_pbr_mat(stage, "/World/Materials/PorcelainWhite", (0.58, 0.58, 0.60), rough=0.22, metal=0.0, clearcoat=0.30)
    mat_green_wood = _define_pbr_mat(stage, "/World/Materials/BrushGreenWood", (0.13, 0.40, 0.05), rough=0.32, metal=0.0, clearcoat=0.35)
    mat_board = _define_pbr_mat(stage, "/World/Materials/BoardBlack", (0.028, 0.030, 0.034), rough=0.74, metal=0.02)
    mat_kraft = _define_pbr_mat(stage, "/World/Materials/KraftBorder", (0.48, 0.40, 0.28), rough=0.85, metal=0.0)
    mat_sponge_green = _define_pbr_mat(stage, "/World/Materials/SpongeGreenBase", (0.045, 0.190, 0.075), rough=0.94, metal=0.0)

    # RDK S600-32G Materials
    mat_s600_shroud = _define_pbr_mat(stage, "/World/Materials/S600Shroud", (0.036, 0.038, 0.042), rough=0.38, metal=0.45, clearcoat=0.10)
    mat_s600_pcb = _define_pbr_mat(stage, "/World/Materials/S600PCB", (0.022, 0.026, 0.024), rough=0.62, metal=0.08)
    mat_s600_orange = _define_pbr_mat(stage, "/World/Materials/S600Orange", (0.76, 0.22, 0.02), rough=0.30, metal=0.05, clearcoat=0.25)
    mat_s600_fan = _define_pbr_mat(
        stage,
        "/World/Materials/S600FanGrille",
        (0.45, 0.45, 0.48),
        rough=0.42,
        metal=0.35,
        tex_path=f"./textures/{fan_png.name}",
        tex_repeat=(1.0, 1.0),
    )
    mat_usb_blue = _define_pbr_mat(stage, "/World/Materials/USB3Blue", (0.03, 0.24, 0.68), rough=0.35, metal=0.05)
    mat_cable_white = _define_pbr_mat(stage, "/World/Materials/CableWhite", (0.58, 0.58, 0.60), rough=0.60, metal=0.0)

    mat_led = UsdShade.Material.Define(stage, "/World/Materials/LEDGreen")
    sh_led = UsdShade.Shader.Define(stage, "/World/Materials/LEDGreen/Shader")
    sh_led.CreateIdAttr("UsdPreviewSurface")
    sh_led.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.08, 0.65, 0.16))
    sh_led.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.12, 2.20, 0.35))
    sh_led.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.15)
    mat_led.CreateSurfaceOutput().ConnectToSource(sh_led.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    # A. Dynamic Glossy Wet Sable Brush Hair Material (`roughness=0.28, clearcoat=0.65`)
    mat_hair = UsdShade.Material.Define(stage, "/World/Materials/BrushHairDynamic")
    sh_hair = UsdShade.Shader.Define(stage, "/World/Materials/BrushHairDynamic/Shader")
    sh_hair.CreateIdAttr("UsdPreviewSurface")
    sh_hair.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.28)
    sh_hair.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    sh_hair.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.65)
    sh_hair.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.08)
    hair_col_in = sh_hair.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    hair_col_in.Set(Gf.Vec3f(*[float(x) * 0.64 for x in bristle_seq[0]]))
    for fi, br in enumerate(bristle_seq):
        hair_col_in.Set(Gf.Vec3f(*[float(x) * 0.64 for x in br]), Usd.TimeCode(fi))
    mat_hair.CreateSurfaceOutput().ConnectToSource(sh_hair.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    # B. Translucent Refractive-Look Water & Swirling Ink Plume Material (`ior=1.333, roughness=0.025, clearcoat=1.0`)
    mat_water_live = UsdShade.Material.Define(stage, "/World/Materials/BowlWaterLiveMat")
    sh_water = UsdShade.Shader.Define(stage, "/World/Materials/BowlWaterLiveMat/Shader")
    sh_water.CreateIdAttr("UsdPreviewSurface")
    sh_water.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.025)
    sh_water.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    sh_water.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.333)
    sh_water.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(1.0)
    sh_water.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.02)
    sh_water.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.90, 0.92, 0.95))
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
    w_tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.72, 0.72, 0.72, 1.0))
    w_tx.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.0, 0.0, 0.0, 0.04))
    sh_water.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(w_tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    sh_water.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(w_tx.CreateOutput("a", Sdf.ValueTypeNames.Float))
    mat_water_live.CreateSurfaceOutput().ConnectToSource(sh_water.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    # C. Dynamic Porous Cellulose Sponge Material (`SpongeLiveMat`, `roughness=0.92`)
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
    sp_tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.68, 0.66, 0.62, 1.0))
    sh_sp.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(sp_tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    mat_sponge_live.CreateSurfaceOutput().ConnectToSource(sh_sp.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    # Animated Bookmark Canvas Material
    bm_live_mat = UsdShade.Material.Define(stage, "/World/Materials/BookmarkLive")
    bm_sh = UsdShade.Shader.Define(stage, "/World/Materials/BookmarkLive/Shader")
    bm_sh.CreateIdAttr("UsdPreviewSurface")
    bm_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.88)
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
    bm_tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.67, 0.65, 0.62, 1.0))
    bm_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(bm_tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    bm_live_mat.CreateSurfaceOutput().ConnectToSource(bm_sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    bm_disp_mat = _define_pbr_mat(
        stage,
        "/World/Materials/BookmarkDisplay",
        (0.66, 0.64, 0.61),
        rough=0.88,
        metal=0.0,
        tex_path="./disp_uv.png",
    )

    # ---- 1. Author Three True Deformable Time-Sampled Physics Meshes ----
    # A. `/World/DeformableBrushTuft` (world-space time-sampled spline tuft)
    try:
        tuft_mesh = define_animated_usd_tuft_mesh(
            stage=stage,
            prim_path="/World/DeformableBrushTuft",
            vertices_seq=tuft_verts,
            normals_seq=tuft_norms,
            face_indices_i32=tuft_faces,
            face_counts_i32=tuft_counts,
            material=mat_hair,
        )
        tuft_mesh.CreateDoubleSidedAttr(True)
    except Exception:
        _author_time_sampled_deformable_mesh(
            stage=stage,
            prim_path="/World/DeformableBrushTuft",
            verts_seq=tuft_verts,
            norms_seq=tuft_norms,
            faces_flat=tuft_faces,
            counts_flat=tuft_counts,
            uvs=None,
            material=mat_hair,
            double_sided=True,
        )

    # B. `/World/BowlFluid/WaterSurface` (3D wave heightfield + Beer-Lambert RGBA swirl ink)
    bowl_xf = UsdGeom.Xform.Define(stage, "/World/BowlFluid")
    bowl_xf.AddTranslateOp().Set(Gf.Vec3d(float(bowl_pos[0]), float(bowl_pos[1]), float(bowl_pos[2])))
    _author_time_sampled_deformable_mesh(
        stage=stage,
        prim_path="/World/BowlFluid/WaterSurface",
        verts_seq=water_verts,
        norms_seq=water_norms,
        faces_flat=water_faces,
        counts_flat=water_counts,
        uvs=water_uvs,
        material=mat_water_live,
        double_sided=True,
    )

    # C. `/World/DeformableSponge/YellowTop` (3D viscoelastic indented cellulose sponge)
    sp_xf = UsdGeom.Xform.Define(stage, "/World/DeformableSponge")
    sp_xf.AddTranslateOp().Set(Gf.Vec3d(float(sponge_pos[0]), float(sponge_pos[1]), float(sponge_pos[2])))
    sp_xf.AddRotateZOp().Set(float(sponge_yaw_deg))
    _author_time_sampled_deformable_mesh(
        stage=stage,
        prim_path="/World/DeformableSponge/YellowTop",
        verts_seq=sponge_verts,
        norms_seq=sponge_norms,
        faces_flat=sponge_faces,
        counts_flat=sponge_counts,
        uvs=sponge_uvs,
        material=mat_sponge_live,
        double_sided=True,
    )

    has_xml_green_base = any(gname == "sponge_green_base" for _, gname, *_ in fk["geoms_meta"])
    if not has_xml_green_base:
        gb_xyz, gb_uvs, gb_faces, gb_counts = build_sponge_mesh_topology(
            size_xyz=(0.070, 0.048, 0.005),
            nx=20,
            ny=14,
            nz=2,
            center_z=0.0025,
            corner_fillet=0.0045,
        )
        gb_norms = _recompute_vertex_normals_batch(gb_xyz[None, :, :], gb_faces)[0]
        gb_mesh = UsdGeom.Mesh.Define(stage, "/World/DeformableSponge/GreenScrubBase")
        gb_mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
        gb_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        gb_mesh.CreateDoubleSidedAttr(True)
        gb_mesh.CreatePointsAttr(_to_vt_vec3f_array(gb_xyz))
        gb_mesh.CreateNormalsAttr(_to_vt_vec3f_array(gb_norms))
        gb_mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        gb_mesh.CreateFaceVertexIndicesAttr(_to_vt_int_array(gb_faces))
        gb_mesh.CreateFaceVertexCountsAttr(_to_vt_int_array(gb_counts))
        gb_pv = UsdGeom.PrimvarsAPI(gb_mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        gb_pv.Set(_to_vt_vec2f_array(gb_uvs))
        UsdShade.MaterialBindingAPI.Apply(gb_mesh.GetPrim()).Bind(mat_sponge_green)

    # ---- 2. Warm Cozy Walnut Tea-Parlor Study Lighting + Grazing Ripple/Contact Fill ----
    key_rgb = (1.00, 0.92, 0.80)
    if HDRI_PATH.exists():
        dome = UsdLux.DomeLight.Define(stage, "/World/StudioHDRI")
        dome.CreateTextureFileAttr(Sdf.AssetPath(str(HDRI_PATH)))
        dome.CreateTextureFormatAttr("latlong")
        dome.CreateIntensityAttr(72.0)
        dome.CreateColorAttr(Gf.Vec3f(*key_rgb))
        dome.AddRotateZOp().Set(125.0)

    aim = (0.28, 0.02, 0.10)
    key = UsdLux.RectLight.Define(stage, "/World/KeySoftbox")
    UsdLux.ShapingAPI.Apply(key.GetPrim()).CreateShapingFocusAttr(1.8)
    key.AddTranslateOp().Set(Gf.Vec3d(1.15, 0.95, 1.45))
    key.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((1.15, 0.95, 1.45), aim)))
    key.CreateWidthAttr(0.80)
    key.CreateHeightAttr(0.65)
    key.CreateIntensityAttr(1580.0)
    key.CreateColorAttr(Gf.Vec3f(*key_rgb))

    ovh = UsdLux.RectLight.Define(stage, "/World/OverheadBounce")
    ovh.AddTranslateOp().Set(Gf.Vec3d(0.28, -0.16, 1.90))
    ovh.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((0.28, -0.16, 1.90), aim)))
    ovh.CreateWidthAttr(1.35)
    ovh.CreateHeightAttr(1.10)
    ovh.CreateIntensityAttr(275.0)
    ovh.CreateDiffuseAttr(0.78)
    ovh.CreateColorAttr(Gf.Vec3f(0.98, 0.95, 0.90))

    ret = UsdLux.RectLight.Define(stage, "/World/FrontWallReturn")
    ret.AddTranslateOp().Set(Gf.Vec3d(-0.65, 1.05, 1.05))
    ret.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((-0.65, 1.05, 1.05), aim)))
    ret.CreateWidthAttr(0.95)
    ret.CreateHeightAttr(1.00)
    ret.CreateIntensityAttr(220.0)
    ret.CreateDiffuseAttr(0.65)
    ret.CreateColorAttr(Gf.Vec3f(1.00, 0.94, 0.86))

    rim_fill = UsdLux.RectLight.Define(stage, "/World/MacroRimFill")
    rim_fill.AddTranslateOp().Set(Gf.Vec3d(0.85, -0.75, 0.88))
    rim_fill.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((0.85, -0.75, 0.88), (0.36, -0.12, 0.02))))
    rim_fill.CreateWidthAttr(0.70)
    rim_fill.CreateHeightAttr(0.55)
    rim_fill.CreateIntensityAttr(185.0)
    rim_fill.CreateDiffuseAttr(0.70)
    rim_fill.CreateColorAttr(Gf.Vec3f(1.00, 0.96, 0.90))

    # ---- 3. Four Synchronized Cameras (`HeroCam`, `MacroSideCam`, `TopGeminiCam`, `WristCam`) ----
    hero_eye = np.array([0.86, 0.44, 0.52], dtype=float)
    hero_R = _look_at_R(hero_eye, (0.27, 0.01, 0.14))
    hcam = UsdGeom.Camera.Define(stage, "/World/HeroCam")
    hcam.AddTranslateOp().Set(Gf.Vec3d(*hero_eye.tolist()))
    hcam.AddOrientOp().Set(_rot_to_gf_quatf(hero_R))
    hcam.CreateFocalLengthAttr(22.5)
    hcam.CreateHorizontalApertureAttr(36.0)
    hcam.CreateVerticalApertureAttr(20.25)
    hcam.CreateFStopAttr(0.0)
    hcam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))

    macro_eye = np.array([0.570, -0.250, 0.145], dtype=float)
    macro_R = _look_at_R(macro_eye, (0.388, -0.136, 0.012))
    mcam = UsdGeom.Camera.Define(stage, "/World/MacroSideCam")
    mcam.AddTranslateOp().Set(Gf.Vec3d(*macro_eye.tolist()))
    mcam.AddOrientOp().Set(_rot_to_gf_quatf(macro_R))
    mcam.CreateFocalLengthAttr(26.5)
    mcam.CreateHorizontalApertureAttr(36.0)
    mcam.CreateVerticalApertureAttr(20.25)
    mcam.CreateFStopAttr(0.0)
    mcam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 20.0))

    tcam = UsdGeom.Camera.Define(stage, "/World/TopGeminiCam")
    tcam.AddTranslateOp().Set(Gf.Vec3d(*fk["top_pos"]))
    tcam.AddOrientOp().Set(_rot_to_gf_quatf(np.array(fk["top_rot"])))
    tcam.CreateFocalLengthAttr(20.0)
    tcam.CreateHorizontalApertureAttr(24.0)
    tcam.CreateVerticalApertureAttr(13.5)
    tcam.CreateFStopAttr(0.0)
    tcam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 20.0))

    wcam = UsdGeom.Camera.Define(stage, "/World/WristCam")
    _set_animated_xform(wcam, [np.array(p) for p in fk["wrist_pos"]], [np.array(r) for r in fk["wrist_rot"]])
    wcam.CreateFocalLengthAttr(18.0)
    wcam.CreateHorizontalApertureAttr(24.0)
    wcam.CreateVerticalApertureAttr(13.5)
    wcam.CreateFStopAttr(0.0)
    wcam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 20.0))

    # ---- 4. Official Wrist RealSense D455 + Overhead Orbbec Gemini 336L USD Sensors ----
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

    if ORBBEC_336L_USD.exists():
        R_orb = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
        orb_h = UsdGeom.Xform.Define(stage, "/World/OverheadOrbbecGemini336L")
        orb_h.AddTranslateOp().Set(Gf.Vec3d(0.340, 0.040, 0.482))
        orb_h.AddOrientOp().Set(_rot_to_gf_quatf(R_orb))
        orb_ref = UsdGeom.Xform.Define(stage, "/World/OverheadOrbbecGemini336L/Gemini336L")
        orb_ref.GetPrim().GetReferences().AddReference(str(ORBBEC_336L_USD))

    # ---- 5. Emit All Non-Skipped Rigid CAD & Workstation Geoms ----
    ink_mats: dict[int, Any] = {}
    extra_meshes: dict[str, dict[str, Any]] = fk.get("extra_meshes", {})

    for g, gname, gtype, gsize, grgba, mname, mat_name in fk["geoms_meta"]:
        safe = f"G_{g}_{''.join(c if c.isalnum() else '_' for c in gname)}"
        ppath = f"/World/{safe}"
        pos_s = [np.array(p) for p in fk["g_pos"][str(g)]]
        rot_s = [np.array(r) for r in fk["g_rot"][str(g)]]

        if mat_name == "live_bookmark_mat" or gname == "bookmark_core":
            bmat = bm_live_mat
        elif mat_name == "display_bookmark_mat":
            bmat = bm_disp_mat
        elif gname == "sponge_green_base" or "sponge_green" in mat_name or "sponge_green" in gname:
            bmat = mat_sponge_green
        elif mat_name == "p7_anodized_black":
            bmat = mat_p7
        elif mat_name == "g2_anodized_black":
            bmat = mat_g2
        elif mat_name == "stainless_bowl" or gname.startswith(("basin_wall", "basin_rim", "basin_bottom", "basin_flange", "bowl_")):
            bmat = mat_bowl
        elif mat_name == "saucer_dark" or gname == "basin_saucer":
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
        elif mat_name == "kraft_border":
            bmat = mat_kraft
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
            rgb_lin = tuple(float(grgba[i]) * 0.62 for i in range(3))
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

    # ---- 6. Compose Walnut Carved Tea-Parlor Study (`ax=2.60, ay=5.25, yaw=-153.0`) + Deep Walnut Desk ----
    ax, ay, yaw = 2.60, 5.25, -153.0
    if STUDY_ROOM_USD.exists():
        placement = UsdGeom.Xform.Define(stage, "/World/Architecture")
        interior = stage.DefinePrim("/World/Architecture/Interior")
        interior.GetReferences().AddReference(str(STUDY_ROOM_USD))
        for ch in list(interior.GetChildren()):
            if ch.GetName() in (
                "model_TeaTable",
                "model_TeaTableChair",
                "model_TeaTableChair_01",
                "model_TeaTableChair01",
                "model_potted_plant_04",
            ):
                ch.SetActive(False)

        ang = math.radians(yaw)
        placement.AddTranslateOp().Set(
            Gf.Vec3d(
                -math.cos(ang) * ax + math.sin(ang) * ay,
                -math.sin(ang) * ax - math.cos(ang) * ay,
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
        sx = 0.84 / float(raw.GetMax()[0] - raw.GetMin()[0])
        sy = 0.92 / float(raw.GetMax()[1] - raw.GetMin()[1])
        sz = 0.78 / float(raw.GetMax()[2] - raw.GetMin()[2])
        cx = 0.5 * float(raw.GetMin()[0] + raw.GetMax()[0])
        cy = 0.5 * float(raw.GetMin()[1] + raw.GetMax()[1])
        wb.AddTranslateOp().Set(Gf.Vec3d(0.24 - cx * sx, 0.01 - cy * sy, -float(raw.GetMax()[2]) * sz))
        wb.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))

    stage.GetRootLayer().Save()
    print(
        f"[Physical Study USD] Exported {out_usdc} in {time.monotonic() - t_exp0:.1f}s "
        f"({n_frames} frames @ {fps} FPS, tuft_V={tuft_verts.shape[1]}, "
        f"water_V={water_verts.shape[1]}, sponge_V={sponge_verts.shape[1]}, milestones={milestones})",
        flush=True,
    )
    return out_usdc


# ======================================================================================
# 5. Isaac Sim 5.1 RTX PathTracing Renderer (5 Milestone Stills + Full 4-Cam Quad MP4s)
# ======================================================================================

def render_physical_study(
    usdc_path: Path,
    out_dir: Path,
    video_spp: int = 20,
    still_spp: int = 128,
    stills_only: bool = False,
) -> None:
    """Render 5 x 128-SPP milestone stills (`_main.png` + `_studio_quad.png`) and full 20-FPS
    `steady_lighting` + `shutter.expose` BT.709 CRF-16 videos (`_main.mp4` + `_quad_4cam.mp4`).
    """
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
    settings.set("/rtx/pathtracing/clampSpp", 0)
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
    settings.set("/rtx/post/tonemap/filmIso", 860.0)

    usd_ctx = omni.usd.get_context()
    timeline = omni.timeline.get_timeline_interface()
    rep.orchestrator.set_capture_on_play(False)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    usd_ctx.open_stage(str(usdc_path))
    stage = usd_ctx.get_stage()
    timeline.pause()

    fps = int(round(stage.GetTimeCodesPerSecond() or 20))
    end_tc = int(round(stage.GetEndTimeCode()))
    num_frames = end_tc + 1

    m_json = usdc_path.parent / "milestones.json"
    if m_json.exists():
        m_loaded = json.loads(m_json.read_text(encoding="utf-8"))
        if isinstance(m_loaded, dict):
            milestones = [int(x) for x in m_loaded.get("frames", [end_tc])]
            m_names = [str(x) for x in m_loaded.get("names", list(MILESTONE_NAMES))]
        else:
            milestones = [int(x) for x in m_loaded]
            m_names = list(MILESTONE_NAMES)
    else:
        milestones = [
            max(0, num_frames // 8),
            max(0, num_frames // 3),
            max(0, num_frames // 2),
            max(0, (3 * num_frames) // 4),
            end_tc,
        ]
        m_names = list(MILESTONE_NAMES)

    studio_lights = {
        "/World/KeySoftbox",
        "/World/OverheadBounce",
        "/World/FrontWallReturn",
        "/World/MacroRimFill",
    }
    for prim in stage.Traverse():
        pstr = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            attr_rb = prim.GetAttribute("physics:rigidBodyEnabled")
            if attr_rb:
                attr_rb.Set(False)
        if pstr == "/World/StudioHDRI":
            continue
        if pstr in studio_lights:
            attr = prim.GetAttribute("inputs:intensity")
            if attr and attr.Get() is not None:
                attr.Set(float(attr.Get()) * 1.60)
            continue
        if prim.HasAPI(UsdLux.LightAPI) or prim.GetTypeName().endswith("Light"):
            attr = prim.GetAttribute("inputs:intensity")
            if attr and attr.Get() is not None:
                attr.Set(float(attr.Get()) * 0.38)

    for _ in range(12):
        app.update()

    # HeroCam @ 1280x720 + MacroSideCam / TopGeminiCam / WristCam @ native 960x540 HD for 1920x1080 2x2 Quad
    rp_hero = rep.create.render_product("/World/HeroCam", (1280, 720), name="PhysicalStudyHero")
    rp_macro = rep.create.render_product("/World/MacroSideCam", (960, 540), name="PhysicalStudyMacroC931")
    rp_top = rep.create.render_product("/World/TopGeminiCam", (960, 540), name="PhysicalStudyTop336L")
    rp_wrist = rep.create.render_product("/World/WristCam", (960, 540), name="PhysicalStudyWrist")

    ann_hero = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_macro = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_top = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_wrist = rep.AnnotatorRegistry.get_annotator("rgb")

    ann_hero.attach([rp_hero])
    ann_macro.attach([rp_macro])
    ann_top.attach([rp_top])
    ann_wrist.attach([rp_wrist])

    # Warmup shader & dynamic texture graph on final frame
    settings.set("/rtx/pathtracing/spp", 1)
    settings.set("/rtx/pathtracing/totalSpp", 1)
    timeline.set_current_time(end_tc / fps)
    timeline.commit()
    for _ in range(14):
        rep.orchestrator.step(rt_subframes=2, delta_time=0.0, wait_for_render=True)

    # ---- 1. Render 5 x 128-SPP Milestone Stills (`_main.png` 1280x720 + `_studio_quad.png` 1920x1080) ----
    if still_spp > 0:
        settings.set("/rtx/pathtracing/spp", still_spp)
        settings.set("/rtx/pathtracing/totalSpp", still_spp)

        for m_idx, mf in enumerate(milestones):
            mf_clamped = int(np.clip(int(mf), 0, end_tc))
            timeline.set_current_time(mf_clamped / fps)
            timeline.commit()
            rep.orchestrator.step(rt_subframes=2, delta_time=0.0, wait_for_render=True)

            h_pil = Image.fromarray(np.asarray(ann_hero.get_data())[:, :, :3].copy()).filter(ImageFilter.GaussianBlur(0.38))
            m_pil = Image.fromarray(np.asarray(ann_macro.get_data())[:, :, :3].copy()).filter(ImageFilter.GaussianBlur(0.32))
            t_pil = Image.fromarray(np.asarray(ann_top.get_data())[:, :, :3].copy()).filter(ImageFilter.GaussianBlur(0.32))
            w_pil = Image.fromarray(np.asarray(ann_wrist.get_data())[:, :, :3].copy()).filter(ImageFilter.GaussianBlur(0.32))

            tag = m_names[m_idx] if m_idx < len(m_names) else f"m_{m_idx}"
            main_png = out_dir / f"isaac_study_{tag}_main.png"
            quad_png = out_dir / f"isaac_study_{tag}_studio_quad.png"

            h_pil.save(main_png)
            quad_arr = compose_studio_quad_1080p(
                np.asarray(h_pil),
                np.asarray(m_pil),
                np.asarray(t_pil),
                np.asarray(w_pil),
            )
            Image.fromarray(quad_arr).save(quad_png)
            print(f"[MILESTONE STILL] {tag} (frame {mf_clamped}) -> {main_png.name} + {quad_png.name} ({time.monotonic() - t0:.1f}s)", flush=True)

    # ---- 2. Render Full 20-FPS Synchronized 4-Camera Video Sequence ----
    if not stills_only:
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
            if (f + 1) % 60 == 0 or f == num_frames - 1:
                print(f"  [ISAAC 4-CAM CAPTURE] {f + 1}/{num_frames} ({time.monotonic() - t_vid:.1f}s)", flush=True)

        print("[POST] Running PiPER-Xiangqi steady_lighting + 180-deg shutter.expose across 4 cameras...", flush=True)
        h_post = list(expose(steady_lighting(hero_seq), fps))
        del hero_seq
        m_post = list(expose(steady_lighting(macro_seq), fps))
        del macro_seq
        t_post = list(expose(steady_lighting(top_seq), fps))
        del top_seq
        w_post = list(expose(steady_lighting(wrist_seq), fps))
        del wrist_seq

        main_mp4 = out_dir / "isaac_study_physical_v2_main.mp4"
        quad_mp4 = out_dir / "isaac_study_physical_v2_quad_4cam.mp4"

        encode_bt709_mp4(h_post, main_mp4, 1280, 720, fps)

        def _gen_quad_frames():
            for hi, mi, ti, wi in zip(h_post, m_post, t_post, w_post):
                yield compose_studio_quad_1080p(hi, mi, ti, wi)

        encode_bt709_mp4(_gen_quad_frames(), quad_mp4, 1920, 1080, fps)
        print(
            f"[ISAAC VIDEO DONE] Saved {main_mp4.name} (1280x720) + {quad_mp4.name} (1920x1080) "
            f"in {time.monotonic() - t0:.1f}s!",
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


# ======================================================================================
# 6. Two-Mode CLI Entrypoint
# ======================================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Export & render physical study USD stage in Isaac Sim 5.1 RTX.")
    ap.add_argument("--export-only", action="store_true", help="Export binary .usdc stage & textures without starting SimulationApp.")
    ap.add_argument("--render-only", action="store_true", help="Render existing .usdc stage in Isaac Sim 5.1 without standalone pxr import.")
    ap.add_argument("--stills-only", action="store_true", help="Render only the 5 x 128-SPP milestone stills (`_main.png` + `_studio_quad.png`).")
    ap.add_argument("--npz", type=Path, default=DEFAULT_TRAJ_NPZ, help="Input physical multicolor trajectory .npz path.")
    ap.add_argument("--xml", type=Path, default=DEFAULT_CAD_XML, help="MuJoCo workstation XML path.")
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR, help="Output USD stage directory.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output stills & MP4 directory.")
    ap.add_argument("--video-spp", type=int, default=20, help="PathTracing samples per pixel per frame for video.")
    ap.add_argument("--still-spp", type=int, default=128, help="PathTracing samples per pixel for milestone stills.")
    args = ap.parse_args()

    usdc_path = args.stage_dir / "physical_study.usdc"

    if args.export_only:
        export_physical_study_usdc(stage_dir=args.stage_dir, npz_path=args.npz, cad_xml_path=args.xml)
        return

    if args.render_only:
        render_physical_study(
            usdc_path=usdc_path,
            out_dir=args.out_dir,
            video_spp=args.video_spp,
            still_spp=args.still_spp,
            stills_only=args.stills_only,
        )
        return

    # Full pipeline: run `--export-only` in an isolated subprocess so standalone `pxr` is NEVER
    # imported in this process prior to `SimulationApp` initialization!
    export_env = dict(os.environ)
    export_env["CUDA_VISIBLE_DEVICES"] = "-1"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--export-only",
            "--npz",
            str(args.npz),
            "--xml",
            str(args.xml),
            "--stage-dir",
            str(args.stage_dir),
        ],
        env=export_env,
        check=True,
    )
    render_physical_study(
        usdc_path=usdc_path,
        out_dir=args.out_dir,
        video_spp=args.video_spp,
        still_spp=args.still_spp,
        stills_only=args.stills_only,
    )


if __name__ == "__main__":
    main()
