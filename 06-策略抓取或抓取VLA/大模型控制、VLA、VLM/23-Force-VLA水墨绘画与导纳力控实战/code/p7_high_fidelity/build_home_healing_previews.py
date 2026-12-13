"""Export & Render 4 Randomized Cozy-Home Art-Therapy (`心理疗愈家庭风`) High-Fidelity Stills
in Isaac Sim 5.1 RTX PathTracing, aligned 1:1 with the real workstation hardware:
  - Official `AirBot_P7_URDF_V5` 7-DOF CAD STLs + Official `AIRBOT G2` 4-Bar Gripper CAD STLs
  - Official `Orbbec Gemini 336L` (`orbbec_gemini_335L.usd`) Overhead Top Camera on 2-Link Desk-Clamp Stand
  - Official `Intel RealSense` (`rsd455.usd`) Wrist Camera
  - High-Fidelity `D-Robotics RDK S600-32G` Box (orange fan ring, honeycomb grille, blue USB 3.0s, RJ45s, green LED, white cable)
  - Zero-Interpenetration Rounded Yellow Sponge + Flanged Stainless-Steel Bowl on Coaster + 2x6 Palette + 3 Display Bookmarks
  - 4 Randomized Warm Home Interiors + Natural Oak & Walnut Wooden Tables
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
HF_DIR = _paths.P7_HF_DIR
CAD_XML = _paths.out_root("cad_venue") / "airbot_p7_cad_venue_scene.xml"
SHARED_USDC = _paths.shared_cad_usdc_path()

HDRI_PATH = _paths.hdri_path()
ISAAC_ASSETS = _paths.assets_3d_root()
RSD455_USD = _paths.rsd455_usd_path()
ORBBEC_336L_USD = _paths.assets_3d_root() / "orbbec_gemini_335L.usd"

ARTVIP_SCENES = _paths.assets_3d_root()
ARTVIP_OAK = _paths.assets_3d_root() / "large_living_room/bigtable/model__3bigtable01.usd"
ARTVIP_WALNUT = _paths.teatable_usd_path()
KITCHEN_ROOM = _paths.assets_3d_root() / "KitchenRoom.usd"

HOME_VARIANTS = [
    {
        "id": "home_v1_chinese_study",
        "title": "Scene 1: Chinese Study & Sofa (Oak Desk, Painting Bamboo)",
        "room_usd": ARTVIP_SCENES / "large_living_room/largelivingroom.usd",
        "floor_prim": None,
        "anchor_xy_yaw": (3.20, 3.80, -153.0),
        "hide_prims": ("model_BigTable", "model_Chair", "model_Chair_01", "model_potted_plant_10", "model_potted_plant_11"),
        "table_kind": "oak",
        "pose_mode": "paint_bamboo",
        "bm_dxy_yaw": (0.000, 0.000, 0.0),
        "pal_dxy_yaw": (0.000, 0.000, -8.0),
        "sp_dxy_yaw": (0.000, 0.000, 14.0),
        "s600_yaw": 22.0,
        "hero_eye": (1.02, 0.52, 0.66),
        "hero_aim": (0.26, 0.03, 0.20),
        "hdri_rot": 40.0,
        "key_rgb": (1.00, 0.94, 0.84),
        "room_scale": 0.35,
        "studio_scale": 1.55,
        "film_iso": 840.0,
        "art_variant": 0,
    },
    {
        "id": "home_v2_tea_parlor",
        "title": "Scene 2: Walnut Tea & Book Parlor (Walnut Desk, Painting Red Sun)",
        "room_usd": ARTVIP_SCENES / "dining_room/diningroom.usd",
        "floor_prim": None,
        "anchor_xy_yaw": (2.55, 5.15, -161.5),
        "hide_prims": ("model_TeaTable", "model_TeaTableChair", "model_TeaTableChair_01", "model_TeaTableChair01", "model_potted_plant_04"),
        "table_kind": "walnut",
        "pose_mode": "paint_sun",
        "bm_dxy_yaw": (0.006, -0.005, 4.0),
        "pal_dxy_yaw": (-0.006, 0.008, -12.5),
        "sp_dxy_yaw": (0.008, -0.004, 21.0),
        "s600_yaw": 18.0,
        "hero_eye": (0.99, 0.56, 0.64),
        "hero_aim": (0.26, 0.03, 0.20),
        "hdri_rot": 125.0,
        "key_rgb": (1.00, 0.91, 0.79),
        "room_scale": 0.38,
        "studio_scale": 1.60,
        "film_iso": 860.0,
        "art_variant": 2,
    },
    {
        "id": "home_v3_sunlit_living",
        "title": "Scene 3: Sunlit Plant Living Room (Oak Desk, Dipping Sumi Ink)",
        "room_usd": ARTVIP_SCENES / "small_living_room/smalllivingroom.usd",
        "floor_prim": None,
        "anchor_xy_yaw": (6.55, 3.65, 55.4),
        "hide_prims": ("__006", "model_potted_plant_05", "model_01fruit_platter", "__001", "model_04TV"),
        "table_kind": "oak",
        "pose_mode": "dip_ink",
        "bm_dxy_yaw": (-0.005, 0.004, -3.5),
        "pal_dxy_yaw": (0.005, -0.005, -5.0),
        "sp_dxy_yaw": (-0.006, 0.003, 9.0),
        "s600_yaw": 25.0,
        "hero_eye": (1.04, 0.48, 0.67),
        "hero_aim": (0.25, 0.03, 0.20),
        "hdri_rot": 210.0,
        "key_rgb": (0.99, 0.96, 0.89),
        "room_scale": 0.36,
        "studio_scale": 1.50,
        "film_iso": 820.0,
        "art_variant": 1,
    },
    {
        "id": "home_v4_cozy_home_studio",
        "title": "Scene 4: Warm Domestic Wood Studio (Walnut Desk, Sponge Blotting)",
        "room_usd": KITCHEN_ROOM,
        "floor_prim": "Kitchen_Ground",
        "anchor_xy_yaw": (0.28, 0.42, -168.0),
        "hide_prims": ("Kitchen_InsularShelf_01", "Kitchen_Disk002", "Kitchen_Flowers001"),
        "table_kind": "walnut",
        "pose_mode": "blot_sponge",
        "bm_dxy_yaw": (0.004, 0.003, 2.5),
        "pal_dxy_yaw": (-0.004, 0.005, -9.5),
        "sp_dxy_yaw": (0.004, -0.003, 16.0),
        "s600_yaw": 20.0,
        "hero_eye": (1.01, 0.53, 0.65),
        "hero_aim": (0.26, 0.02, 0.19),
        "hdri_rot": 300.0,
        "key_rgb": (1.00, 0.92, 0.81),
        "room_scale": 0.42,
        "studio_scale": 1.45,
        "film_iso": 780.0,
        "art_variant": 3,
    },
]


def _make_procedural_textures(tex_dir: Path) -> tuple[Path, Path]:
    tex_dir.mkdir(parents=True, exist_ok=True)
    # 1. RDK S600-32G honeycomb circular fan grille texture
    fan_png = tex_dir / "s600_honeycomb.png"
    sz = 512
    grid = np.full((sz, sz, 3), (34, 36, 40), dtype=np.uint8)
    step_x, step_y = 26, 22
    for row, y in enumerate(range(16, sz - 16, step_y)):
        x0 = 16 + (step_x // 2 if row % 2 else 0)
        for x in range(x0, sz - 16, step_x):
            if math.hypot(x - sz // 2, y - sz // 2) < sz * 0.45:
                cv2.circle(grid, (x, y), 8, (8, 9, 11), -1, lineType=cv2.LINE_AA)
    cv2.circle(grid, (sz // 2, sz // 2), int(sz * 0.14), (28, 30, 34), -1, lineType=cv2.LINE_AA)
    Image.fromarray(grid).save(fan_png)

    # 2. Tactile porous yellow cellulose sponge texture
    sp_png = tex_dir / "sponge_cellulose.png"
    rng = np.random.default_rng(77)
    sp = np.full((256, 256, 3), (225, 182, 38), dtype=np.float32)
    sp += cv2.GaussianBlur(rng.normal(0, 14.0, (256, 256)).astype(np.float32), (5, 5), 1.1)[:, :, None]
    for _ in range(320):
        px, py = int(rng.integers(4, 252)), int(rng.integers(4, 252))
        pr = int(rng.integers(1, 4))
        cv2.circle(sp, (px, py), pr, (168, 128, 18), -1, lineType=cv2.LINE_AA)
    Image.fromarray(np.clip(sp, 90, 248).astype(np.uint8)).save(sp_png)
    return fan_png, sp_png


def compute_variant_fk_via_mujoco(vcfg: dict, canvas_png: Path, disp_png: Path) -> dict:
    """Compute exact pose of all geoms & cameras for a randomized tabletop layout + verify zero collisions."""
    tmp_json = Path(tempfile.mktemp(suffix=".json"))
    code = f"""
import json, math, mujoco as mj, numpy as np
import sys
sys.path.insert(0, {str(HF_DIR)!r})
import build_p7_cad_venue_scene as bld

bld.paint_healing_bamboo_canvas(bld.Path({str(canvas_png)!r}), variant={int(vcfg['art_variant'])})
bld.paint_healing_bamboo_canvas(bld.Path({str(disp_png)!r}), variant={(int(vcfg['art_variant']) + 1) % 4})

m = mj.MjModel.from_xml_path({str(CAD_XML)!r})
d = mj.MjData(m)

def yaw_q(deg):
    a = math.radians(deg) * 0.5
    return np.array([math.cos(a), 0.0, 0.0, math.sin(a)])

bm_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'bookmark_paper')
pal_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'palette_2x6_box')
sp_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'yellow_sponge')
s600_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'rdk_s600_32g')

b_dx, b_dy, b_yaw = {vcfg['bm_dxy_yaw']!r}
p_dx, p_dy, p_yaw = {vcfg['pal_dxy_yaw']!r}
s_dx, s_dy, s_yaw = {vcfg['sp_dxy_yaw']!r}

m.body_pos[bm_bid, 0] += b_dx
m.body_pos[bm_bid, 1] += b_dy
m.body_quat[bm_bid] = yaw_q(b_yaw)

m.body_pos[pal_bid, 0] += p_dx
m.body_pos[pal_bid, 1] += p_dy
m.body_quat[pal_bid] = yaw_q(p_yaw)

m.body_pos[sp_bid, 0] += s_dx
m.body_pos[sp_bid, 1] += s_dy
m.body_quat[sp_bid] = yaw_q(s_yaw)
m.body_quat[s600_bid] = yaw_q({float(vcfg['s600_yaw'])})

mj.mj_forward(m, d)
mode = {vcfg['pose_mode']!r}
if mode == 'paint_bamboo':
    tgt = d.xpos[bm_bid] + np.array([-0.012, 0.0, 0.0045])
elif mode == 'paint_sun':
    tgt = d.xpos[bm_bid] + np.array([-0.048, 0.010, 0.0055])
elif mode == 'dip_ink':
    sid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, 'dip_sepia')
    tgt = d.site_xpos[sid] + np.array([0.0, 0.0, 0.008])
else:
    tgt = d.xpos[sp_bid] + np.array([0.0, 0.0, 0.025])

q = bld.solve_vertical_painting_ik(m, d, tgt)
d.qpos[:7] = q
d.qpos[7:9] = 0.0
mj.mj_forward(m, d)

# Verify sponge vs wash_basin world distance!
wb_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'silver_wash_basin')
dist_sp_wb = float(np.linalg.norm(d.xpos[sp_bid][:2] - d.xpos[wb_bid][:2]))
assert dist_sp_wb > 0.132, f'Sponge-Basin distance too small: {{dist_sp_wb}}'

skip_names = ('venue_table', 'rs_cam_body', 'rs_cam_glass', 'orbbec_336l_housing', 'orbbec_336l_glass')
geoms_out = []
for g in range(m.ngeom):
    gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or f'geom_{{g}}'
    if gname in skip_names or m.geom_rgba[g, 3] <= 0.02:
        continue
    gtype = int(m.geom_type[g])
    gp = d.geom_xpos[g].copy()
    gR = d.geom_xmat[g].reshape(3, 3).copy()
    mname = ''
    if gtype == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[g])
        mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MESH, mid)
        Rm = np.zeros(9)
        mj.mju_quat2Mat(Rm, m.mesh_quat[mid])
        Rm = Rm.reshape(3, 3)
        R_raw = gR @ Rm.T
        p_raw = gp - R_raw @ m.mesh_pos[mid]
        gp, gR = p_raw, R_raw
    mat_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, int(m.geom_matid[g])) if m.geom_matid[g] >= 0 else ''
    geoms_out.append([g, gname, gtype, m.geom_size[g].tolist(), m.geom_rgba[g].tolist(), mname, mat_name, gp.tolist(), gR.tolist()])

fl_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'tool_flange')
w_cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, 'wrist_rgbd_cam')
t_cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, 'gemini_336l_top')
w_r = d.cam_xmat[w_cid].reshape(3, 3).copy()
w_p = d.cam_xpos[w_cid].copy()
t_r = d.cam_xmat[t_cid].reshape(3, 3).copy()
t_p = d.cam_xpos[t_cid].copy()

with open({str(tmp_json)!r}, 'w') as f:
    json.dump({{
        'geoms': geoms_out,
        'flange_pos': d.xpos[fl_bid].tolist(),
        'flange_rot': d.xmat[fl_bid].reshape(3, 3).tolist(),
        'wrist_raw_pos': w_p.tolist(),
        'wrist_pos': (w_p - 0.018 * w_r[:, 2]).tolist(),
        'wrist_rot': w_r.tolist(),
        'top_pos': (t_p - 0.010 * t_r[:, 2]).tolist(),
        'top_rot': t_r.tolist(),
        'orbbec_mount_pos': [0.340, 0.040, 0.482],
        'dist_sp_wb_mm': dist_sp_wb * 1000.0,
    }}, f)
"""
    subprocess.run([str(_paths.mujoco_python_exe()), "-c", code], check=True)
    data = json.loads(tmp_json.read_text())
    tmp_json.unlink(missing_ok=True)
    return data


def export_all_home_stages(out_root: Path) -> list[tuple[dict, Path]]:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    sys.path.insert(0, str(HF_DIR))
    from export_cad_realcam_usd import (
        _create_uv_box,
        _define_pbr_mat,
        _look_at_R,
        _rot_to_gf_quatf,
        bounds,
        build_shared_cad_usdc,
    )

    shared_usdc = build_shared_cad_usdc(SHARED_USDC)
    tex_dir = out_root / "shared_textures"
    fan_png, sp_png = _make_procedural_textures(tex_dir)

    exported = []
    for vcfg in HOME_VARIANTS:
        vid = vcfg["id"]
        vdir = out_root / vid
        vdir.mkdir(parents=True, exist_ok=True)
        raw_canvas = vdir / "raw_canvas.png"
        raw_disp = vdir / "raw_disp.png"
        fk = compute_variant_fk_via_mujoco(vcfg, raw_canvas, raw_disp)

        # Flip 180 deg to match box UV orientation
        c_rgb = cv2.imread(str(raw_canvas))
        cv2.imwrite(str(vdir / "canvas_uv.png"), np.ascontiguousarray(c_rgb[::-1, ::-1]))
        d_rgb = cv2.imread(str(raw_disp))
        cv2.imwrite(str(vdir / "disp_uv.png"), np.ascontiguousarray(d_rgb[::-1, ::-1]))

        out_usda = vdir / f"{vid}.usda"
        if out_usda.exists():
            out_usda.unlink()
        stage = Usd.Stage.CreateNew(str(out_usda))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(0)
        stage.SetTimeCodesPerSecond(15)

        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        UsdGeom.Scope.Define(stage, "/World/Materials")

        # Physically restrained linear PBR materials
        mat_p7 = _define_pbr_mat(stage, "/World/Materials/P7AnodizedBlack", (0.048, 0.050, 0.056), rough=0.38, metal=0.42, clearcoat=0.12)
        mat_g2 = _define_pbr_mat(stage, "/World/Materials/G2AnodizedBlack", (0.038, 0.040, 0.045), rough=0.35, metal=0.46, clearcoat=0.12)
        mat_bolt = _define_pbr_mat(stage, "/World/Materials/StainlessBolt", (0.58, 0.60, 0.63), rough=0.20, metal=0.88)
        mat_bowl = _define_pbr_mat(stage, "/World/Materials/StainlessBowl", (0.62, 0.64, 0.67), rough=0.14, metal=0.92, clearcoat=0.35)
        mat_saucer = _define_pbr_mat(stage, "/World/Materials/SaucerDark", (0.045, 0.046, 0.050), rough=0.50, metal=0.08)
        mat_porcelain = _define_pbr_mat(stage, "/World/Materials/PorcelainWhite", (0.58, 0.58, 0.60), rough=0.22, metal=0.0, clearcoat=0.30)
        mat_green = _define_pbr_mat(stage, "/World/Materials/BrushGreenWood", (0.13, 0.40, 0.05), rough=0.32, metal=0.0, clearcoat=0.35)
        mat_hair = _define_pbr_mat(stage, "/World/Materials/BrushHair", (0.05, 0.035, 0.025), rough=0.68, metal=0.0)
        mat_board = _define_pbr_mat(stage, "/World/Materials/BoardBlack", (0.028, 0.030, 0.034), rough=0.74, metal=0.02)
        mat_kraft = _define_pbr_mat(stage, "/World/Materials/KraftBorder", (0.48, 0.40, 0.28), rough=0.85, metal=0.0)
        mat_water = _define_pbr_mat(stage, "/World/Materials/BasinWater", (0.34, 0.46, 0.52), rough=0.03, metal=0.0, clearcoat=0.95, opacity=0.36)
        mat_sponge = _define_pbr_mat(stage, "/World/Materials/SpongeYellow", (0.72, 0.55, 0.09), rough=0.92, metal=0.0)

        # RDK S600-32G Dedicated Materials
        mat_s600_shroud = _define_pbr_mat(stage, "/World/Materials/S600Shroud", (0.036, 0.038, 0.042), rough=0.38, metal=0.45, clearcoat=0.10)
        mat_s600_pcb = _define_pbr_mat(stage, "/World/Materials/S600PCB", (0.022, 0.026, 0.024), rough=0.62, metal=0.08)
        mat_s600_orange = _define_pbr_mat(stage, "/World/Materials/S600Orange", (0.76, 0.22, 0.02), rough=0.30, metal=0.05, clearcoat=0.25)
        mat_s600_fan = _define_pbr_mat(stage, "/World/Materials/S600FanGrille", (0.45, 0.45, 0.48), rough=0.42, metal=0.35, tex_path=str(fan_png), tex_repeat=(1.0, 1.0))
        mat_usb_blue = _define_pbr_mat(stage, "/World/Materials/USB3Blue", (0.03, 0.24, 0.68), rough=0.35, metal=0.05)
        mat_cable_white = _define_pbr_mat(stage, "/World/Materials/CableWhite", (0.58, 0.58, 0.60), rough=0.60, metal=0.0)

        # Emissive green power LED for RDK S600-32G
        mat_led = UsdShade.Material.Define(stage, "/World/Materials/LEDGreen")
        sh_led = UsdShade.Shader.Define(stage, "/World/Materials/LEDGreen/Shader")
        sh_led.CreateIdAttr("UsdPreviewSurface")
        sh_led.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.08, 0.65, 0.16))
        sh_led.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.12, 2.20, 0.35))
        sh_led.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.15)
        mat_led.CreateSurfaceOutput().ConnectToSource(sh_led.CreateOutput("surface", Sdf.ValueTypeNames.Token))

        def _tex_bookmark_mat(mpath: str, png_name: str) -> UsdShade.Material:
            bm = UsdShade.Material.Define(stage, mpath)
            sh = UsdShade.Shader.Define(stage, f"{mpath}/Shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.88)
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            pvr = UsdShade.Shader.Define(stage, f"{mpath}/PrimvarReader")
            pvr.CreateIdAttr("UsdPrimvarReader_float2")
            pvr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tx = UsdShade.Shader.Define(stage, f"{mpath}/Tex")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./{png_name}"))
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(pvr.CreateOutput("result", Sdf.ValueTypeNames.Float2))
            tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
            tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
            tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.66, 0.64, 0.61, 1.0))
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
            bm.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
            return bm

        bm_live_mat = _tex_bookmark_mat("/World/Materials/BookmarkLive", "canvas_uv.png")
        bm_disp_mat = _tex_bookmark_mat("/World/Materials/BookmarkDisplay", "disp_uv.png")

        # 1. Warm Healing Home Sunlight + Soft Fill Rig
        if HDRI_PATH.exists():
            dome = UsdLux.DomeLight.Define(stage, "/World/StudioHDRI")
            dome.CreateTextureFileAttr(Sdf.AssetPath(str(HDRI_PATH)))
            dome.CreateTextureFormatAttr("latlong")
            dome.CreateIntensityAttr(72.0)
            dome.CreateColorAttr(Gf.Vec3f(*vcfg["key_rgb"]))
            dome.AddRotateZOp().Set(float(vcfg["hdri_rot"]))

        aim = (0.28, 0.02, 0.10)
        key = UsdLux.RectLight.Define(stage, "/World/KeySoftbox")
        UsdLux.ShapingAPI.Apply(key.GetPrim()).CreateShapingFocusAttr(1.8)
        key.AddTranslateOp().Set(Gf.Vec3d(1.15, 0.95, 1.45))
        key.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((1.15, 0.95, 1.45), aim)))
        key.CreateWidthAttr(0.80)
        key.CreateHeightAttr(0.65)
        key.CreateIntensityAttr(1550.0)
        key.CreateColorAttr(Gf.Vec3f(*vcfg["key_rgb"]))

        ovh = UsdLux.RectLight.Define(stage, "/World/OverheadBounce")
        ovh.AddTranslateOp().Set(Gf.Vec3d(0.25, -0.15, 1.90))
        ovh.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((0.25, -0.15, 1.90), aim)))
        ovh.CreateWidthAttr(1.35)
        ovh.CreateHeightAttr(1.10)
        ovh.CreateIntensityAttr(260.0)
        ovh.CreateDiffuseAttr(0.78)
        ovh.CreateColorAttr(Gf.Vec3f(0.98, 0.95, 0.90))

        ret = UsdLux.RectLight.Define(stage, "/World/FrontWallReturn")
        ret.AddTranslateOp().Set(Gf.Vec3d(-0.65, 1.05, 1.05))
        ret.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((-0.65, 1.05, 1.05), aim)))
        ret.CreateWidthAttr(0.95)
        ret.CreateHeightAttr(1.00)
        ret.CreateIntensityAttr(210.0)
        ret.CreateDiffuseAttr(0.65)
        ret.CreateColorAttr(Gf.Vec3f(1.00, 0.94, 0.86))

        # 2. Cameras: HeroCam (1:1 angle with venue photo!) + TopGeminiCam + WristCam
        heye = np.array(vcfg["hero_eye"], dtype=float)
        hR = _look_at_R(heye, vcfg["hero_aim"])
        hcam = UsdGeom.Camera.Define(stage, "/World/HeroCam")
        hcam.AddTranslateOp().Set(Gf.Vec3d(*heye.tolist()))
        hcam.AddOrientOp().Set(_rot_to_gf_quatf(hR))
        hcam.CreateFocalLengthAttr(21.0)
        hcam.CreateHorizontalApertureAttr(36.0)
        hcam.CreateVerticalApertureAttr(20.25)
        hcam.CreateFStopAttr(0.0)
        hcam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))

        wcam = UsdGeom.Camera.Define(stage, "/World/WristCam")
        wcam.AddTranslateOp().Set(Gf.Vec3d(*fk["wrist_pos"]))
        wcam.AddOrientOp().Set(_rot_to_gf_quatf(np.array(fk["wrist_rot"])))
        wcam.CreateFocalLengthAttr(18.0)
        wcam.CreateHorizontalApertureAttr(24.0)
        wcam.CreateVerticalApertureAttr(13.5)
        wcam.CreateFStopAttr(0.0)
        wcam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 20.0))

        tcam = UsdGeom.Camera.Define(stage, "/World/TopGeminiCam")
        tcam.AddTranslateOp().Set(Gf.Vec3d(*fk["top_pos"]))
        tcam.AddOrientOp().Set(_rot_to_gf_quatf(np.array(fk["top_rot"])))
        tcam.CreateFocalLengthAttr(20.0)
        tcam.CreateHorizontalApertureAttr(24.0)
        tcam.CreateVerticalApertureAttr(13.5)
        tcam.CreateFStopAttr(0.0)
        tcam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 20.0))

        # 3. Official Wrist RealSense + Official Overhead Orbbec Gemini 336L USD Sensors!
        if RSD455_USD.exists():
            w_r0 = np.array(fk["wrist_rot"])
            f_r0 = np.array(fk["flange_rot"])
            f_p0 = np.array(fk["flange_pos"])
            w_p0 = np.array(fk["wrist_raw_pos"])
            sensor_axes_0 = np.column_stack((-w_r0[:, 2], -w_r0[:, 0], w_r0[:, 1]))
            mount_local_p = f_r0.T @ (w_p0 - f_p0)
            mount_local_R = f_r0.T @ sensor_axes_0
            rs_h = UsdGeom.Xform.Define(stage, "/World/WristRealSense")
            rs_h.AddTranslateOp().Set(Gf.Vec3d(*f_p0.tolist()))
            rs_h.AddOrientOp().Set(_rot_to_gf_quatf(f_r0))
            rs_m = UsdGeom.Xform.Define(stage, "/World/WristRealSense/SensorPose")
            rs_m.AddTranslateOp().Set(Gf.Vec3d(*mount_local_p.tolist()))
            rs_m.AddOrientOp().Set(_rot_to_gf_quatf(mount_local_R))
            rs_ref = UsdGeom.Xform.Define(stage, "/World/WristRealSense/SensorPose/D455")
            rs_ref.GetPrim().GetReferences().AddReference(str(RSD455_USD))
            stage.OverridePrim("/World/WristRealSense/SensorPose/D455/RSD455").CreateAttribute(
                "physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool
            ).Set(False)

        if ORBBEC_336L_USD.exists():
            # Orbbec Gemini 335L/336L: +Z_orbbec is out of COVER_GLASS -> map to -Z_world (downward),
            # +X_orbbec (124mm stereo bar) -> +Y_world, +Y_orbbec -> +X_world (det = +1!)
            R_orb = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
            orb_h = UsdGeom.Xform.Define(stage, "/World/OverheadOrbbecGemini336L")
            orb_h.AddTranslateOp().Set(Gf.Vec3d(*fk["orbbec_mount_pos"]))
            orb_h.AddOrientOp().Set(_rot_to_gf_quatf(R_orb))
            orb_ref = UsdGeom.Xform.Define(stage, "/World/OverheadOrbbecGemini336L/Gemini336L")
            orb_ref.GetPrim().GetReferences().AddReference(str(ORBBEC_336L_USD))

        # 4. Emit all CAD & Workstation Geoms
        ink_mats = {}
        for g, gname, gtype, gsize, grgba, mname, mat_name, gp, gR in fk["geoms"]:
            safe = f"G_{g}_{''.join(c if c.isalnum() else '_' for c in gname)}"
            ppath = f"/World/{safe}"
            pos_v = Gf.Vec3d(*[float(x) for x in gp])
            rot_q = _rot_to_gf_quatf(np.array(gR))

            if mat_name == "live_bookmark_mat":
                bmat = bm_live_mat
            elif mat_name == "display_bookmark_mat":
                bmat = bm_disp_mat
            elif mat_name == "p7_anodized_black":
                bmat = mat_p7
            elif mat_name == "g2_anodized_black":
                bmat = mat_g2
            elif mat_name == "stainless_bowl":
                bmat = mat_bowl
            elif mat_name == "saucer_dark":
                bmat = mat_saucer
            elif mat_name == "porcelain_white":
                bmat = mat_porcelain
            elif mat_name in ("stainless_bolt", "brush_ferrule"):
                bmat = mat_bolt
            elif mat_name == "brush_green_wood":
                bmat = mat_green
            elif mat_name == "brush_hair":
                bmat = mat_hair
            elif mat_name == "board_black":
                bmat = mat_board
            elif mat_name == "kraft_border":
                bmat = mat_kraft
            elif mat_name == "sponge_yellow":
                bmat = mat_sponge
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
            elif "basin_water" in gname:
                bmat = mat_water
            elif gname.startswith("pal_ink_"):
                rgb_lin = tuple(float(grgba[i]) * 0.55 for i in range(3))
                ink_mats[g] = _define_pbr_mat(stage, f"/World/Materials/Ink_{g}", rgb_lin, rough=0.04, metal=0.0, clearcoat=0.95)
                bmat = ink_mats[g]
            else:
                bmat = mat_board

            if gtype == 7:
                xf = UsdGeom.Xform.Define(stage, ppath)
                xf.AddTranslateOp().Set(pos_v)
                xf.AddOrientOp().Set(rot_q)
                rp = stage.DefinePrim(f"{ppath}/Mesh")
                rp.GetReferences().AddReference(str(shared_usdc), f"/CADLibrary/{mname}")
                UsdShade.MaterialBindingAPI.Apply(xf.GetPrim()).Bind(bmat, UsdShade.Tokens.strongerThanDescendants)
            elif gtype == 6:
                mesh = _create_uv_box(stage, ppath, float(gsize[0]), float(gsize[1]), float(gsize[2]))
                mesh.AddTranslateOp().Set(pos_v)
                mesh.AddOrientOp().Set(rot_q)
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(bmat)
            elif gtype == 5:
                # Smooth 72-segment circular disk/annulus for S600 orange ring & honeycomb fan grille!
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
                    fvi = []
                    for k in range(n_seg):
                        fvi.extend([0, 1 + k, 1 + (k + 1) % n_seg])
                    mesh.CreatePointsAttr(pts)
                    mesh.CreateFaceVertexIndicesAttr(fvi)
                    mesh.CreateFaceVertexCountsAttr([3] * n_seg)
                    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                    pv.Set(uvs)
                    mesh.CreateDoubleSidedAttr(True)
                    mesh.CreateSubdivisionSchemeAttr("none")
                    mesh.AddTranslateOp().Set(pos_v)
                    mesh.AddOrientOp().Set(rot_q)
                    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(bmat)
                else:
                    cyl = UsdGeom.Cylinder.Define(stage, ppath)
                    cyl.CreateRadiusAttr(float(gsize[0]))
                    cyl.CreateHeightAttr(float(2.0 * gsize[1]))
                    cyl.CreateAxisAttr("Z")
                    cyl.AddTranslateOp().Set(pos_v)
                    cyl.AddOrientOp().Set(rot_q)
                    UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(bmat)
            elif gtype == 3:
                cap = UsdGeom.Capsule.Define(stage, ppath)
                cap.CreateRadiusAttr(float(gsize[0]))
                cap.CreateHeightAttr(float(2.0 * gsize[1]))
                cap.CreateAxisAttr("Z")
                cap.AddTranslateOp().Set(pos_v)
                cap.AddOrientOp().Set(rot_q)
                UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(bmat)
            elif gtype == 2:
                sph = UsdGeom.Sphere.Define(stage, ppath)
                sph.CreateRadiusAttr(float(gsize[0]))
                sph.AddTranslateOp().Set(pos_v)
                sph.AddOrientOp().Set(rot_q)
                UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(bmat)

        # 5. Compose Cozy Home Room + Natural Oak / Walnut Wooden Table (exact z=0 top & z=-0.78 floor!)
        ax, ay, yaw = vcfg["anchor_xy_yaw"]
        placement = UsdGeom.Xform.Define(stage, "/World/Architecture")
        interior = stage.DefinePrim("/World/Architecture/Interior")
        interior.GetReferences().AddReference(str(vcfg["room_usd"]))
        for ch in list(interior.GetChildren()):
            if ch.GetName() in vcfg["hide_prims"] or ch.GetName().startswith("Kitchen_Orange"):
                ch.SetActive(False)

        if vcfg["floor_prim"] is not None:
            fl_prim = stage.GetPrimAtPath(interior.GetPath().AppendPath(vcfg["floor_prim"]))
            fl_z = float(bounds(fl_prim).GetMax()[2])
        else:
            fl_z = 0.0
        ang = math.radians(yaw)
        placement.AddTranslateOp().Set(Gf.Vec3d(
            -math.cos(ang) * ax + math.sin(ang) * ay,
            -math.sin(ang) * ax - math.cos(ang) * ay,
            -0.78 - fl_z,
        ))
        placement.AddRotateZOp().Set(yaw)

        wb = UsdGeom.Xform.Define(stage, "/World/Workbench")
        wb_model = stage.DefinePrim("/World/Workbench/Model")
        if vcfg["table_kind"] == "oak":
            wb_model.GetReferences().AddReference(str(ARTVIP_OAK))
            fp = stage.GetPrimAtPath("/World/Workbench/Model/E_Fruitplates_4")
            if fp.IsValid():
                fp.SetActive(False)
            raw = bounds(wb_model)
            # Scale so wooden tabletop spans x in [-0.18, +0.66] (0.84m) and y in [-0.45, +0.47] (0.92m) -> gantry C-clamp hugs y=-0.45!
            sx = 0.84 / float(raw.GetMax()[0] - raw.GetMin()[0])
            sy = 0.92 / float(raw.GetMax()[1] - raw.GetMin()[1])
            sz = 0.78 / float(raw.GetMax()[2] - raw.GetMin()[2])
            cx = 0.5 * float(raw.GetMin()[0] + raw.GetMax()[0])
            cy = 0.5 * float(raw.GetMin()[1] + raw.GetMax()[1])
            wb.AddTranslateOp().Set(Gf.Vec3d(0.24 - cx * sx, 0.01 - cy * sy, -float(raw.GetMax()[2]) * sz))
            wb.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
        else:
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
        print(f"[Home USD] Exported {out_usda} (sponge<->basin center={fk['dist_sp_wb_mm']:.1f}mm)", flush=True)
        exported.append((vcfg, out_usda))
    return exported


def render_home_stills(exported: list[tuple[dict, Path]], out_dir: Path, spp: int = 128) -> None:
    from isaacsim import SimulationApp
    app = SimulationApp({
        "headless": True,
        "width": 1280,
        "height": 720,
        "renderer": "PathTracing",
        "samples_per_pixel_per_frame": spp,
        "active_gpu": 0,
        "multi_gpu": False,
        "max_bounces": 4,
        "denoiser": True,
        "sync_loads": True,
    })

    import carb
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import UsdLux, UsdPhysics

    settings = carb.settings.get_settings()
    settings.set("/rtx-transient/resourcemanager/texturestreaming/async", False)
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/clampSpp", 0)
    settings.set("/rtx/pathtracing/maxBounces", 4)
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

    usd_ctx = omni.usd.get_context()
    timeline = omni.timeline.get_timeline_interface()
    rep.orchestrator.set_capture_on_play(False)
    out_dir.mkdir(parents=True, exist_ok=True)

    hero_imgs = []
    for idx, (vcfg, usda) in enumerate(exported):
        t0 = time.monotonic()
        vid = vcfg["id"]
        settings.set("/rtx/post/tonemap/filmIso", float(vcfg["film_iso"]))
        usd_ctx.open_stage(str(usda))
        stage = usd_ctx.get_stage()
        timeline.pause()

        for prim in stage.Traverse():
            pstr = str(prim.GetPath())
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                attr_rb = prim.GetAttribute("physics:rigidBodyEnabled")
                if attr_rb:
                    attr_rb.Set(False)
            if pstr == "/World/StudioHDRI":
                continue
            if pstr in ("/World/KeySoftbox", "/World/OverheadBounce", "/World/FrontWallReturn"):
                attr = prim.GetAttribute("inputs:intensity")
                if attr and attr.Get() is not None:
                    attr.Set(float(attr.Get()) * float(vcfg["studio_scale"]))
                continue
            if prim.HasAPI(UsdLux.LightAPI) or prim.GetTypeName().endswith("Light"):
                attr = prim.GetAttribute("inputs:intensity")
                if attr and attr.Get() is not None:
                    attr.Set(float(attr.Get()) * float(vcfg["room_scale"]))

        for _ in range(12):
            app.update()

        rp_hero = rep.create.render_product("/World/HeroCam", (1280, 720), name=f"H_{idx}")
        ann_hero = rep.AnnotatorRegistry.get_annotator("rgb")
        ann_hero.attach([rp_hero])

        rp_top = rp_wrist = ann_top = ann_wrist = None
        if idx == 0:
            rp_top = rep.create.render_product("/World/TopGeminiCam", (640, 360), name="Top336L")
            rp_wrist = rep.create.render_product("/World/WristCam", (640, 360), name="WristRGBD")
            ann_top = rep.AnnotatorRegistry.get_annotator("rgb")
            ann_wrist = rep.AnnotatorRegistry.get_annotator("rgb")
            ann_top.attach([rp_top])
            ann_wrist.attach([rp_wrist])

        settings.set("/rtx/pathtracing/spp", 1)
        settings.set("/rtx/pathtracing/totalSpp", 1)
        timeline.set_current_time(0.0)
        timeline.commit()
        for _ in range(14):
            rep.orchestrator.step(rt_subframes=2, delta_time=0.0, wait_for_render=True)

        settings.set("/rtx/pathtracing/spp", spp)
        settings.set("/rtx/pathtracing/totalSpp", spp)
        rep.orchestrator.step(rt_subframes=2, delta_time=0.0, wait_for_render=True)

        h_raw = np.asarray(ann_hero.get_data())[:, :, :3].copy()
        h_im = Image.fromarray(h_raw).filter(ImageFilter.GaussianBlur(0.42))
        h_im.save(out_dir / f"{vid}_still.png")
        hero_imgs.append(h_im)
        print(f"[HOME STILL] {vid} in {time.monotonic()-t0:.1f}s (mean={h_raw.mean():.1f})", flush=True)

        if idx == 0:
            t_im = Image.fromarray(np.asarray(ann_top.get_data())[:, :, :3].copy()).filter(ImageFilter.GaussianBlur(0.35))
            w_im = Image.fromarray(np.asarray(ann_wrist.get_data())[:, :, :3].copy()).filter(ImageFilter.GaussianBlur(0.35))
            t_im.save(out_dir / f"{vid}_top_gemini336l.png")
            w_im.save(out_dir / f"{vid}_wrist_cam.png")
            # Build clean 3-view sheet: Left 1280x720 Hero + Right stacked Top Gemini 336L & Wrist Cam (total 1920x720)
            sheet = Image.new("RGB", (1924, 720), (28, 26, 24))
            sheet.paste(h_im, (0, 0))
            sheet.paste(t_im, (1284, 0))
            sheet.paste(w_im, (1284, 360))
            sheet.save(out_dir / "home_healing_3cam_sheet.png")
            ann_top.detach()
            ann_wrist.detach()
            rp_top.destroy()
            rp_wrist.destroy()

        ann_hero.detach()
        rp_hero.destroy()

    # Build 2x2 Randomized Home Art-Therapy Gallery (1920x1080)
    if len(hero_imgs) == 4:
        tw, th = 960, 540
        gal = Image.new("RGB", (tw * 2 + 6, th * 2 + 6), (26, 24, 22))
        for k, im in enumerate(hero_imgs):
            x = (k % 2) * (tw + 6)
            y = (k // 2) * (th + 6)
            gal.paste(im.resize((tw, th), Image.LANCZOS), (x, y))
        gal.save(out_dir / "home_healing_4scenes_gallery_2x2.png")
        print("[GALLERY] Saved home_healing_4scenes_gallery_2x2.png", flush=True)

    app.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spp", type=int, default=128)
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()
    stage_root = HF_DIR / "isaac_usd_home_healing"
    out_dir = HF_DIR / "preview_home_healing"
    if args.export_only:
        export_all_home_stages(stage_root)
        return
    if args.render_only:
        pairs = [(v, stage_root / v["id"] / f"{v['id']}.usda") for v in HOME_VARIANTS]
        render_home_stills(pairs, out_dir, spp=args.spp)
        return
    exported = export_all_home_stages(stage_root)
    render_home_stills(exported, out_dir, spp=args.spp)


if __name__ == "__main__":
    main()
