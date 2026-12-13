"""Export High-Fidelity CAD AIRBOT P7 (URDF V5) + Official G2 Gripper + Official RealSense D455
trajectories to 6ec3d12f-grade (`PiPER-Xiangqi` / `optpo_hfsim10_v2`) photorealistic USD stages.

Run with Isaac Sim 5.1 Python (for fast native pxr binary .usdc mesh baking + room composition):
  CUDA_VISIBLE_DEVICES="" /data/Data14TB/envs/tabero-isaaclab23-isaacsim51/bin/python export_cad_realcam_usd.py --npz ...
"""
from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import cv2
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

import sys
_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
VLA_ROOT = _CODE_ROOT
HF_DIR = _paths.P7_HF_DIR
CAD_XML = _paths.out_root("cad_venue") / "airbot_p7_cad_venue_scene.xml"

HDRI_PATH = _paths.hdri_path()
ISAAC_ASSETS = _paths.assets_3d_root()
ISAAC_ENV = ISAAC_ASSETS / "Environments"
ISAAC_PROPS = ISAAC_ASSETS / "Props"
RSD455_USD = _paths.rsd455_usd_path()
FABRIC_TEX = ISAAC_ASSETS / "textures/nv_fabric_square_grid.jpg"


def _rot_to_gf_quatf(Rm: np.ndarray) -> Gf.Quatf:
    tr = float(Rm[0, 0] + Rm[1, 1] + Rm[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (Rm[2, 1] - Rm[1, 2]) / s
        y = (Rm[0, 2] - Rm[2, 0]) / s
        z = (Rm[1, 0] - Rm[0, 1]) / s
    elif Rm[0, 0] > Rm[1, 1] and Rm[0, 0] > Rm[2, 2]:
        s = math.sqrt(1.0 + Rm[0, 0] - Rm[1, 1] - Rm[2, 2]) * 2.0
        w = (Rm[2, 1] - Rm[1, 2]) / s
        x = 0.25 * s
        y = (Rm[0, 1] + Rm[1, 0]) / s
        z = (Rm[0, 2] + Rm[2, 0]) / s
    elif Rm[1, 1] > Rm[2, 2]:
        s = math.sqrt(1.0 + Rm[1, 1] - Rm[0, 0] - Rm[2, 2]) * 2.0
        w = (Rm[0, 2] - Rm[2, 0]) / s
        x = (Rm[0, 1] + Rm[1, 0]) / s
        y = 0.25 * s
        z = (Rm[1, 2] + Rm[2, 1]) / s
    else:
        s = math.sqrt(1.0 + Rm[2, 2] - Rm[0, 0] - Rm[1, 1]) * 2.0
        w = (Rm[1, 0] - Rm[0, 1]) / s
        x = (Rm[0, 2] + Rm[2, 0]) / s
        y = (Rm[1, 2] + Rm[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w*w + x*x + y*y + z*z) + 1e-12
    return Gf.Quatf(w/n, Gf.Vec3f(x/n, y/n, z/n))


def _look_at_R(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    fwd = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
    z_ax = -fwd / np.linalg.norm(fwd)
    up_v = np.asarray(up, dtype=float)
    if abs(np.dot(z_ax, up_v)) > 0.96:
        up_v = np.array([0.0, 1.0, 0.0])
    x_ax = np.cross(up_v, z_ax)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    return np.column_stack([x_ax, y_ax, z_ax])


def _load_stl_smooth_normals(stl_path: Path, crease_deg: float = 40.0):
    """Load binary STL, weld coincident vertices, and compute crease-angle smooth faceVarying normals!"""
    raw = stl_path.read_bytes()
    ntri = struct.unpack("<I", raw[80:84])[0]
    dt = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])
    arr = np.frombuffer(raw, dtype=dt, offset=84, count=ntri)
    tris = arr["v"].reshape(ntri, 3, 3).astype(np.float64)

    # Face normals (area-weighted)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    fn_raw = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn_raw, axis=1, keepdims=True) + 1e-15
    fn_unit = fn_raw / fn_len

    # Weld vertices on 1-micron grid
    flat_v = tris.reshape(-1, 3)
    quant = np.round(flat_v * 1e6).astype(np.int64)
    uniq_q, inv_idx = np.unique(quant, axis=0, return_inverse=True)
    # Representative positions
    uniq_pts = np.zeros((len(uniq_q), 3), dtype=np.float32)
    uniq_pts[inv_idx] = flat_v.astype(np.float32)

    # Group incident faces per welded vertex to compute crease-angle smooth normals
    cos_thr = math.cos(math.radians(crease_deg))
    order = np.argsort(inv_idx, kind="mergesort")
    sorted_vid = inv_idx[order]
    splits = np.flatnonzero(np.diff(sorted_vid)) + 1
    groups = np.split(order, splits)

    fv_normals = np.empty((ntri * 3, 3), dtype=np.float32)
    face_ids = np.arange(ntri * 3) // 3
    for grp in groups:
        if len(grp) == 1:
            fv_normals[grp[0]] = fn_unit[face_ids[grp[0]]]
            continue
        f_idx = face_ids[grp]
        u = fn_unit[f_idx]   # (k, 3)
        w = fn_raw[f_idx]    # area-weighted (k, 3)
        dots = u @ u.T       # (k, k)
        mask = (dots >= cos_thr).astype(np.float64)
        summed = mask @ w    # (k, 3)
        norms = np.linalg.norm(summed, axis=1, keepdims=True) + 1e-15
        fv_normals[grp] = (summed / norms).astype(np.float32)

    return uniq_pts, inv_idx.astype(np.int32), fv_normals


def build_shared_cad_usdc(out_usdc: Path) -> Path:
    """Bake all 13 factory STL meshes once into a fast binary .usdc library with smooth crease normals."""
    if out_usdc.exists() and out_usdc.stat().st_size > 1_000_000:
        return out_usdc
    out_usdc.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out_usdc))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/CADLibrary")
    stage.SetDefaultPrim(root.GetPrim())

    stl_map = {
        "p7_base_mesh": HF_DIR / "AirBot_P7_URDF_V5/meshes/base_link.STL",
        "p7_link1_mesh": HF_DIR / "AirBot_P7_URDF_V5/meshes/Link1.STL",
        "p7_link2_mesh": HF_DIR / "AirBot_P7_URDF_V5/meshes/Link2.STL",
        "p7_link3_mesh": HF_DIR / "AirBot_P7_URDF_V5/meshes/Link3.STL",
        "p7_link4_mesh": HF_DIR / "AirBot_P7_URDF_V5/meshes/Link4.STL",
        "p7_link5_mesh": HF_DIR / "AirBot_P7_URDF_V5/meshes/Link5.STL",
        "p7_link6_mesh": HF_DIR / "AirBot_P7_URDF_V5/meshes/Link6.STL",
        "p7_link7_mesh": HF_DIR / "AirBot_P7_URDF_V5/meshes/Link7.STL",
        "p7_linkE_mesh": HF_DIR / "AirBot_P7_URDF_V5/meshes/LinkE.STL",
        "g2_conn_mesh": HF_DIR / "meshes_g2/eef_connect_base_link.STL",
        "g2_base_mesh": HF_DIR / "meshes_g2/g2_base_link.STL",
        "g2_left_mesh": HF_DIR / "meshes_g2/g2_left_link.STL",
        "g2_right_mesh": HF_DIR / "meshes_g2/g2_right_link.STL",
    }
    for mname, spath in stl_map.items():
        pts, idx, fvn = _load_stl_smooth_normals(spath, crease_deg=40.0)
        mesh = UsdGeom.Mesh.Define(stage, f"/CADLibrary/{mname}")
        mesh.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts])
        mesh.CreateFaceVertexIndicesAttr(idx.tolist())
        mesh.CreateFaceVertexCountsAttr([3] * (len(idx) // 3))
        mesh.CreateNormalsAttr([Gf.Vec3f(float(n[0]), float(n[1]), float(n[2])) for n in fvn])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mesh.CreateSubdivisionSchemeAttr("none")
        print(f"[usdc] Baked {mname}: {len(pts)} welded verts, {len(idx)//3} smooth tris", flush=True)

    stage.GetRootLayer().Save()
    return out_usdc


def _define_pbr_mat(stage: Usd.Stage, path: str, rgb: tuple[float, float, float],
                    rough: float = 0.45, metal: float = 0.0, clearcoat: float = 0.0,
                    opacity: float = 1.0, tex_path: str | None = None,
                    tex_repeat: tuple[float, float] = (1.0, 1.0)) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    if tex_path is not None:
        pvr = UsdShade.Shader.Define(stage, f"{path}/PrimvarReader")
        pvr.CreateIdAttr("UsdPrimvarReader_float2")
        pvr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        pvr_out = pvr.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        xf = UsdShade.Shader.Define(stage, f"{path}/Transform2d")
        xf.CreateIdAttr("UsdTransform2d")
        xf.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(pvr_out)
        xf.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(tex_repeat[0], tex_repeat[1]))
        xf_out = xf.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        tx = UsdShade.Shader.Define(stage, f"{path}/Tex")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_path))
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(xf_out)
        tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(rgb[0], rgb[1], rgb[2], 1.0))
        tx_out = tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx_out)
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
    sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    surf_out = sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf_out)
    return mat


def _set_animated_xform(xf: UsdGeom.Xformable, pos_s: list[np.ndarray], rot_s: list[np.ndarray]) -> None:
    is_stat = (
        np.ptp(np.asarray(pos_s), axis=0).max() < 1e-5
        and np.ptp(np.asarray(rot_s), axis=0).max() < 1e-5
    )
    t_op = xf.AddTranslateOp()
    o_op = xf.AddOrientOp()
    if is_stat:
        t_op.Set(Gf.Vec3d(*[float(x) for x in pos_s[0]]))
        o_op.Set(_rot_to_gf_quatf(rot_s[0]))
    else:
        for i, (p, r) in enumerate(zip(pos_s, rot_s)):
            t_op.Set(Gf.Vec3d(*[float(x) for x in p]), Usd.TimeCode(i))
            o_op.Set(_rot_to_gf_quatf(r), Usd.TimeCode(i))


def _create_uv_box(stage: Usd.Stage, path: str, sx: float, sy: float, sz: float) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    verts = [
        (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz),
        (-sx, sy, -sz), (sx, sy, -sz), (sx, -sy, -sz), (-sx, -sy, -sz),
        (sx, -sy, -sz), (sx, sy, -sz), (sx, sy, sz), (sx, -sy, sz),
        (-sx, sy, -sz), (-sx, -sy, -sz), (-sx, -sy, sz), (-sx, sy, sz),
        (sx, sy, -sz), (-sx, sy, -sz), (-sx, sy, sz), (sx, sy, sz),
        (-sx, -sy, -sz), (sx, -sy, -sz), (sx, -sy, sz), (-sx, -sy, sz),
    ]
    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in verts])
    mesh.CreateFaceVertexIndicesAttr(list(range(24)))
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    uvs = [Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)] * 6
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


def bounds(prim: Usd.Prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    return cache.ComputeWorldBound(prim).ComputeAlignedRange()


def export_fk_kinematics_via_mujoco(npz_path: Path) -> dict:
    """Use MuJoCo Python in subprocess to compute exact per-frame geom & camera poses (JSON for numpy 2.x->1.26 safety)."""
    import subprocess, json, tempfile
    tmp_json = Path(tempfile.mktemp(suffix=".json"))
    code = f"""
import json, mujoco as mj, numpy as np
m = mj.MjModel.from_xml_path({str(CAD_XML)!r})
d = mj.MjData(m)
z = np.load({str(npz_path)!r}, allow_pickle=True)
qpos_seq = z['qpos']
bm_pos_seq, bm_quat_seq = z['bm_pos'], z['bm_quat']
pal_pos_seq, pal_quat_seq = z['pal_pos'], z['pal_quat']
bm_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'bookmark_paper')
pal_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'palette_2x6_box')
flange_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'tool_flange')
wrist_cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, 'gemini_336l_wrist')

geoms_meta = []
mesh_inv = {{}}
for g in range(m.ngeom):
    gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or f'geom_{{g}}'
    if gname in ('venue_table', 'rs_cam_body', 'rs_cam_glass') or m.geom_rgba[g, 3] <= 0.02:
        continue
    gtype = int(m.geom_type[g])
    mname = ''
    if gtype == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[g])
        mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MESH, mid)
        Rm = np.zeros(9)
        mj.mju_quat2Mat(Rm, m.mesh_quat[mid])
        mesh_inv[g] = (m.mesh_pos[mid].copy(), Rm.reshape(3, 3).copy())
    mat_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, int(m.geom_matid[g])) if m.geom_matid[g] >= 0 else ''
    geoms_meta.append([g, gname, gtype, m.geom_size[g].tolist(), m.geom_rgba[g].tolist(), mname, mat_name])

g_pos = {{str(g): [] for g, *_ in geoms_meta}}
g_rot = {{str(g): [] for g, *_ in geoms_meta}}
flange_pos, flange_rot = [], []
wrist_pos, wrist_rot, wrist_raw_pos = [], [], []
l2_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'p7_link2')
l2_gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, 'p7_cad_link2')

for f in range(len(qpos_seq)):
    m.body_pos[bm_bid] = bm_pos_seq[f]
    m.body_quat[bm_bid] = bm_quat_seq[f]
    m.body_pos[pal_bid] = pal_pos_seq[f]
    m.body_quat[pal_bid] = pal_quat_seq[f]
    d.qpos[:len(qpos_seq[f])] = qpos_seq[f]
    mj.mj_forward(m, d)
    for g, *_ in geoms_meta:
        gp = d.geom_xpos[g].copy()
        gR = d.geom_xmat[g].reshape(3, 3).copy()
        if g in mesh_inv:
            mp, mR = mesh_inv[g]
            # Convert MuJoCo COM-principal mesh frame back to raw SolidWorks STL origin frame:
            # v_mj = mR.T @ (v_raw - mp) => v_world = (gp - gR @ mR.T @ mp) + (gR @ mR.T) @ v_raw
            R_raw = gR @ mR.T
            p_raw = gp - R_raw @ mp
            if f == 0 and g == l2_gid:
                err_p = float(np.max(np.abs(p_raw - d.xpos[l2_bid])))
                err_R = float(np.max(np.abs(R_raw - d.xmat[l2_bid].reshape(3, 3))))
                assert err_p < 1e-4 and err_R < 1e-4, f'STL frame mismatch: err_p={{err_p}}, err_R={{err_R}}'
            gp, gR = p_raw, R_raw
        g_pos[str(g)].append(gp.tolist())
        g_rot[str(g)].append(gR.tolist())
    flange_pos.append(d.xpos[flange_bid].tolist())
    flange_rot.append(d.xmat[flange_bid].reshape(3, 3).tolist())
    w_r = d.cam_xmat[wrist_cid].reshape(3, 3).copy()
    w_p = d.cam_xpos[wrist_cid].copy()
    wrist_raw_pos.append(w_p.tolist())
    wrist_pos.append((w_p - 0.018 * w_r[:, 2]).tolist())
    wrist_rot.append(w_r.tolist())

with open({str(tmp_json)!r}, 'w') as fout:
    json.dump({{
        'geoms_meta': geoms_meta, 'g_pos': g_pos, 'g_rot': g_rot,
        'flange_pos': flange_pos, 'flange_rot': flange_rot,
        'wrist_pos': wrist_pos, 'wrist_rot': wrist_rot, 'wrist_raw_pos': wrist_raw_pos,
    }}, fout)
"""
    subprocess.run([str(_paths.mujoco_python_exe()), "-c", code], check=True)
    raw = json.loads(tmp_json.read_text())
    tmp_json.unlink(missing_ok=True)
    return {
        "geoms_meta": [(g, gn, gt, np.array(gs), np.array(gr), mn, matn) for g, gn, gt, gs, gr, mn, matn in raw["geoms_meta"]],
        "g_pos": {int(k): [np.array(x) for x in v] for k, v in raw["g_pos"].items()},
        "g_rot": {int(k): [np.array(x) for x in v] for k, v in raw["g_rot"].items()},
        "flange_pos": [np.array(x) for x in raw["flange_pos"]],
        "flange_rot": [np.array(x) for x in raw["flange_rot"]],
        "wrist_pos": [np.array(x) for x in raw["wrist_pos"]],
        "wrist_rot": [np.array(x) for x in raw["wrist_rot"]],
        "wrist_raw_pos": [np.array(x) for x in raw["wrist_raw_pos"]],
    }


def export_one_realcam_stage(npz_path: Path, shared_usdc: Path, out_root: Path, fps: int = 15) -> Path:
    z = np.load(npz_path, allow_pickle=True)
    canvas_seq = z["canvas_rgb"]
    n_frames = len(canvas_seq)
    stem = npz_path.stem
    scene_dir = out_root / stem
    tex_dir = scene_dir / "canvas_frames"
    tex_dir.mkdir(parents=True, exist_ok=True)

    tex_rels = []
    for f in range(n_frames):
        img_u8 = np.ascontiguousarray(canvas_seq[f][::-1, ::-1], dtype=np.uint8)
        rel = f"canvas_frames/frame_{f:04d}.png"
        cv2.imwrite(str(scene_dir / rel), cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR))
        tex_rels.append(rel)

    fk = export_fk_kinematics_via_mujoco(npz_path)
    out_usda = scene_dir / f"{stem}.usda"
    if out_usda.exists():
        out_usda.unlink()

    stage = Usd.Stage.CreateNew(str(out_usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n_frames - 1)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.GetRootLayer().customLayerData = {"heroStillFrame": n_frames - 1}

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Materials")

    # PiPER-Xiangqi / 6ec3d12f physically restrained linear PBR materials
    mat_p7 = _define_pbr_mat(stage, "/World/Materials/P7AnodizedBlack", (0.046, 0.049, 0.055), rough=0.40, metal=0.40, clearcoat=0.10)
    mat_g2 = _define_pbr_mat(stage, "/World/Materials/G2AnodizedBlack", (0.036, 0.039, 0.044), rough=0.36, metal=0.46, clearcoat=0.10)
    mat_bolt = _define_pbr_mat(stage, "/World/Materials/StainlessBolt", (0.52, 0.54, 0.58), rough=0.22, metal=0.88)
    mat_green = _define_pbr_mat(stage, "/World/Materials/BrushGreenWood", (0.12, 0.38, 0.05), rough=0.34, metal=0.0, clearcoat=0.35)
    mat_hair = _define_pbr_mat(stage, "/World/Materials/BrushHair", (0.06, 0.04, 0.03), rough=0.68, metal=0.0)
    mat_board = _define_pbr_mat(stage, "/World/Materials/BoardBlack", (0.024, 0.026, 0.030), rough=0.72, metal=0.04)
    mat_gold = _define_pbr_mat(stage, "/World/Materials/GoldCorner", (0.44, 0.33, 0.14), rough=0.30, metal=0.78)
    mat_kraft = _define_pbr_mat(stage, "/World/Materials/KraftBorder", (0.46, 0.38, 0.26), rough=0.85, metal=0.0)
    mat_sponge = _define_pbr_mat(stage, "/World/Materials/SpongeYellow", (0.56, 0.44, 0.08), rough=0.94, metal=0.0)
    mat_porcelain = _define_pbr_mat(stage, "/World/Materials/PalettePorcelain", (0.52, 0.53, 0.55), rough=0.24, metal=0.0, clearcoat=0.28)
    mat_water = _define_pbr_mat(stage, "/World/Materials/BasinWater", (0.36, 0.48, 0.56), rough=0.04, metal=0.0, clearcoat=0.90, opacity=0.58)
    mat_cloth = _define_pbr_mat(
        stage, "/World/Materials/VenueBlackCloth",
        (0.035, 0.037, 0.042), rough=0.90, metal=0.0,
        tex_path=str(FABRIC_TEX) if FABRIC_TEX.exists() else None, tex_repeat=(12.0, 10.0),
    )

    # Animated live watercolor bookmark material
    bm_mat = UsdShade.Material.Define(stage, "/World/Materials/BookmarkLiveCanvas")
    bm_sh = UsdShade.Shader.Define(stage, "/World/Materials/BookmarkLiveCanvas/Shader")
    bm_sh.CreateIdAttr("UsdPreviewSurface")
    bm_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.88)
    bm_sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    pvr = UsdShade.Shader.Define(stage, "/World/Materials/BookmarkLiveCanvas/PrimvarReader")
    pvr.CreateIdAttr("UsdPrimvarReader_float2")
    pvr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx = UsdShade.Shader.Define(stage, "/World/Materials/BookmarkLiveCanvas/Tex")
    tx.CreateIdAttr("UsdUVTexture")
    f_in = tx.CreateInput("file", Sdf.ValueTypeNames.Asset)
    f_in.Set(Sdf.AssetPath(f"./{tex_rels[0]}"))
    for fi, rpath in enumerate(tex_rels):
        f_in.Set(Sdf.AssetPath(f"./{rpath}"), Usd.TimeCode(fi))
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(pvr.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    # Restrain bright white paper slightly to realistic linear studio albedo (0.64 scale prevents over-bloom!)
    tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.66, 0.65, 0.63, 1.0))
    bm_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    bm_mat.CreateSurfaceOutput().ConnectToSource(bm_sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    # 1. Studio HDRI + 3-point PiPER-Xiangqi / 6ec3d12f Softbox Rig
    if HDRI_PATH.exists():
        dome = UsdLux.DomeLight.Define(stage, "/World/StudioHDRI")
        dome.CreateTextureFileAttr(Sdf.AssetPath(str(HDRI_PATH)))
        dome.CreateTextureFormatAttr("latlong")
        dome.CreateIntensityAttr(65.0)
        dome.CreateColorAttr(Gf.Vec3f(0.91, 0.94, 1.0))
        dome.AddRotateZOp().Set(35.0)

    aim = (0.24, 0.0, 0.08)
    key = UsdLux.RectLight.Define(stage, "/World/KeySoftbox")
    UsdLux.ShapingAPI.Apply(key.GetPrim()).CreateShapingFocusAttr(2.0)
    _set_animated_xform(key, [np.array([-0.85, -1.15, 1.38])], [_look_at_R((-0.85, -1.15, 1.38), aim)])
    key.CreateWidthAttr(0.65)
    key.CreateHeightAttr(0.55)
    key.CreateIntensityAttr(1750.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.965, 0.895))

    ovh = UsdLux.RectLight.Define(stage, "/World/OverheadBounce")
    _set_animated_xform(ovh, [np.array([0.55, 0.15, 1.95])], [_look_at_R((0.55, 0.15, 1.95), aim)])
    ovh.CreateWidthAttr(1.25)
    ovh.CreateHeightAttr(1.00)
    ovh.CreateIntensityAttr(240.0)
    ovh.CreateDiffuseAttr(0.72)
    ovh.CreateColorAttr(Gf.Vec3f(0.90, 0.94, 1.0))

    ret = UsdLux.RectLight.Define(stage, "/World/FrontWallReturn")
    _set_animated_xform(ret, [np.array([1.25, -0.85, 0.95])], [_look_at_R((1.25, -0.85, 0.95), aim)])
    ret.CreateWidthAttr(0.85)
    ret.CreateHeightAttr(1.00)
    ret.CreateIntensityAttr(165.0)
    ret.CreateDiffuseAttr(0.55)
    ret.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))

    # 2. Full-frame 16:9 Cinema HeroCam (aligned with ref_6ec3d12f_realcam.png) + Official WristCam
    hero_eye = np.array([0.46, -0.84, 0.54])
    hero_R = _look_at_R(hero_eye, (0.19, 0.02, 0.14))
    hcam = UsdGeom.Camera.Define(stage, "/World/HeroCam")
    _set_animated_xform(hcam, [hero_eye], [hero_R])
    hcam.CreateFocalLengthAttr(25.0)
    hcam.CreateHorizontalApertureAttr(36.0)
    hcam.CreateVerticalApertureAttr(20.25)
    hcam.CreateFStopAttr(0.0)
    hcam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))

    wcam = UsdGeom.Camera.Define(stage, "/World/WristCam")
    _set_animated_xform(wcam, fk["wrist_pos"], fk["wrist_rot"])
    wcam.CreateFocalLengthAttr(18.0)
    wcam.CreateHorizontalApertureAttr(24.0)
    wcam.CreateVerticalApertureAttr(13.5)
    wcam.CreateFStopAttr(0.0)
    wcam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 20.0))

    # 3. Official NVIDIA Intel RealSense D455 CAD Asset mounted on animated tool_flange (exact 6ec3d12f convention!)
    if RSD455_USD.exists():
        w_r0 = fk["wrist_rot"][0]
        f_r0 = fk["flange_rot"][0]
        f_p0 = fk["flange_pos"][0]
        w_p0 = fk["wrist_raw_pos"][0]
        sensor_axes_0 = np.column_stack((-w_r0[:, 2], -w_r0[:, 0], w_r0[:, 1]))
        mount_local_p = f_r0.T @ (w_p0 - f_p0)
        mount_local_R = f_r0.T @ sensor_axes_0

        rs_holder = UsdGeom.Xform.Define(stage, "/World/WristRealSense")
        _set_animated_xform(rs_holder, fk["flange_pos"], fk["flange_rot"])
        rs_mount = UsdGeom.Xform.Define(stage, "/World/WristRealSense/SensorPose")
        rs_mount.AddTranslateOp().Set(Gf.Vec3d(*[float(x) for x in mount_local_p]))
        rs_mount.AddOrientOp().Set(_rot_to_gf_quatf(mount_local_R))
        rs_ref = UsdGeom.Xform.Define(stage, "/World/WristRealSense/SensorPose/D455")
        rs_ref.GetPrim().GetReferences().AddReference(str(RSD455_USD))
        rs_over = stage.OverridePrim("/World/WristRealSense/SensorPose/D455/RSD455")
        rs_over.CreateAttribute("physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool).Set(False)

    # 4. Emit all MuJoCo CAD & scene geoms
    #mjGEOM: PLANE=0, HFIELD=1, SPHERE=2, CAPSULE=3, ELLIPSOID=4, CYLINDER=5, BOX=6, MESH=7
    ink_mats: dict[str, UsdShade.Material] = {}
    for g, gname, gtype, gsize, grgba, mname, mat_name in fk["geoms_meta"]:
        safe = f"G_{g}_{''.join(c if c.isalnum() else '_' for c in gname)}"
        prim_path = f"/World/{safe}"
        pos_s, rot_s = fk["g_pos"][g], fk["g_rot"][g]

        # Pick restrained PBR material
        if "bookmark_core" in gname or mat_name == "live_bookmark_mat":
            bind_mat = bm_mat
        elif mat_name == "p7_anodized_black" or gname.startswith("p7_"):
            bind_mat = mat_p7
        elif mat_name == "g2_anodized_black" or gname.startswith(("g2_", "rs_bracket")):
            bind_mat = mat_g2
        elif mat_name in ("stainless_bolt", "brush_ferrule") or "basin_wall" in gname or "basin_bottom" in gname or "clip" in gname:
            bind_mat = mat_bolt
        elif mat_name == "brush_green_wood":
            bind_mat = mat_green
        elif mat_name == "brush_hair":
            bind_mat = mat_hair
        elif mat_name == "board_black":
            bind_mat = mat_board
        elif mat_name == "gold_corner":
            bind_mat = mat_gold
        elif mat_name == "kraft_border":
            bind_mat = mat_kraft
        elif mat_name == "sponge_yellow":
            bind_mat = mat_sponge
        elif "basin_water" in gname:
            bind_mat = mat_water
        elif gname.startswith("pal_ink_"):
            if gname not in ink_mats:
                rgb_lin = tuple(float(grgba[i]) * 0.58 for i in range(3))
                ink_mats[gname] = _define_pbr_mat(stage, f"/World/Materials/Ink_{g}", rgb_lin, rough=0.05, metal=0.0, clearcoat=0.95)
            bind_mat = ink_mats[gname]
        elif gname.startswith("pal_"):
            bind_mat = mat_porcelain
        else:
            bind_mat = mat_board

        if gtype == 7:  # MESH -> reference binary smooth-normal shared_usdc!
            xf = UsdGeom.Xform.Define(stage, prim_path)
            _set_animated_xform(xf, pos_s, rot_s)
            ref_prim = stage.DefinePrim(f"{prim_path}/Mesh")
            ref_prim.GetReferences().AddReference(str(shared_usdc), f"/CADLibrary/{mname}")
            UsdShade.MaterialBindingAPI.Apply(xf.GetPrim()).Bind(bind_mat, UsdShade.Tokens.strongerThanDescendants)
        elif gtype == 6:  # BOX
            mesh = _create_uv_box(stage, prim_path, float(gsize[0]), float(gsize[1]), float(gsize[2]))
            _set_animated_xform(mesh, pos_s, rot_s)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(bind_mat)
        elif gtype == 5:  # CYLINDER
            cyl = UsdGeom.Cylinder.Define(stage, prim_path)
            cyl.CreateRadiusAttr(float(gsize[0]))
            cyl.CreateHeightAttr(float(2.0 * gsize[1]))
            cyl.CreateAxisAttr("Z")
            _set_animated_xform(cyl, pos_s, rot_s)
            UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(bind_mat)
        elif gtype == 3:  # CAPSULE
            cap = UsdGeom.Capsule.Define(stage, prim_path)
            cap.CreateRadiusAttr(float(gsize[0]))
            cap.CreateHeightAttr(float(2.0 * gsize[1]))
            cap.CreateAxisAttr("Z")
            _set_animated_xform(cap, pos_s, rot_s)
            UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(bind_mat)

    # Keep Thorlabs perforated MatteOpticalTop optical breadboard exposed (matching ref_6ec3d12f_realcam.png!)

    # 5. Official 6ec3d12f Architectural Room + Grounded Thorlabs Optical Workbench + Background Lab Props!
    room_usd = ISAAC_ENV / "Simple_Warehouse/warehouse.usd"
    floor_name = "SM_floor60"
    anchor_x, anchor_y, yaw = -3.8, 11.2, -84.0
    placement = UsdGeom.Xform.Define(stage, "/World/Architecture")
    interior = stage.DefinePrim("/World/Architecture/Interior")
    interior.GetReferences().AddReference(str(room_usd))
    for prim in list(interior.GetChildren()):
        if prim.GetName().startswith(("SM_Frame07", "table_low_327")):
            prim.SetActive(False)
    floor = stage.GetPrimAtPath(interior.GetPath().AppendPath(floor_name))
    fl_h = bounds(floor).GetMax()[2]
    ang = math.radians(yaw)
    placement.AddTranslateOp().Set(Gf.Vec3d(
        -math.cos(ang) * anchor_x + math.sin(ang) * anchor_y,
        -math.sin(ang) * anchor_x - math.cos(ang) * anchor_y,
        -0.78 - fl_h,
    ))
    placement.AddRotateZOp().Set(yaw)

    wb = UsdGeom.Xform.Define(stage, "/World/Workbench")
    wb_model = stage.DefinePrim("/World/Workbench/Model")
    wb_model.GetReferences().AddReference(str(ISAAC_PROPS / "Mounts/thor_table.usd"))
    mp = stage.GetPrimAtPath("/World/Workbench/Model/Thor_table/Top/mount_plate")
    if mp.IsValid():
        mp.SetActive(False)
    matte_top = _define_pbr_mat(stage, "/World/Materials/MatteOpticalTop", (0.062, 0.066, 0.074), rough=0.84, metal=0.05)
    top_skin = stage.GetPrimAtPath("/World/Workbench/Model/Thor_table/Top/_07332_11_Top_Skin_750_x_900_x_6mm")
    if top_skin.IsValid():
        UsdShade.MaterialBindingAPI.Apply(top_skin).Bind(matte_top, UsdShade.Tokens.strongerThanDescendants)
    raw = bounds(wb_model)
    sx, sy = 1.38, 1.12
    sz = 0.78 / float(raw.GetMax()[2] - raw.GetMin()[2])
    cx = 0.5 * float(raw.GetMin()[0] + raw.GetMax()[0])
    cy = 0.5 * float(raw.GetMin()[1] + raw.GetMax()[1])
    wb.AddTranslateOp().Set(Gf.Vec3d(0.24 - cx * sx, -cy * sy, -0.001 - float(raw.GetMax()[2]) * sz))
    wb.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))

    # Secondary grounded lab table + KLT bins in background (depth & realism cue matching ref_6ec3d12f_realcam.png!)
    def _grounded(name: str, asset_rel: str, gx: float, gy: float, sup_prim: Usd.Prim):
        h = UsdGeom.Xform.Define(stage, f"/World/Furniture/{name}")
        r = stage.DefinePrim(h.GetPath().AppendChild("Model"))
        r.GetReferences().AddReference(str(ISAAC_PROPS / asset_rel))
        loc = bounds(h.GetPrim())
        sup_z = bounds(sup_prim).GetMax()[2]
        h.AddTranslateOp().Set(Gf.Vec3d(gx, gy, sup_z - loc.GetMin()[2]))
        return h.GetPrim()

    bench = _grounded("OpticalTable", "Mounts/ThorlabsTable/table_instanceable.usd", -0.65, 1.25, floor)
    surf = stage.GetPrimAtPath(bench.GetPath().AppendPath("Model/visuals/visuals"))
    _grounded("PartsBin1", "KLT_Bin/small_KLT.usd", -0.58, 1.25, surf)
    _grounded("PartsBin2", "KLT_Bin/small_KLT.usd", -0.18, 1.25, surf)

    stage.GetRootLayer().Save()
    print(f"[realcam-usd] Exported {out_usda} ({n_frames} frames)", flush=True)
    return out_usda


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, nargs="+", required=True)
    ap.add_argument("--out-dir", type=str, default=str(HF_DIR / "isaac_usd_realcam"))
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    shared_usdc = build_shared_cad_usdc(out_root / "cad_meshes_shared.usdc")
    for p in args.npz:
        export_one_realcam_stage(Path(p), shared_usdc, out_root, fps=args.fps)


if __name__ == "__main__":
    main()
