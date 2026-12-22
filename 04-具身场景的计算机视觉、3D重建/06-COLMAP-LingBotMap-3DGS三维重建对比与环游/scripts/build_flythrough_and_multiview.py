import json, struct
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK = Path("/home/ubuntu/.gemini/antigravity/brain/89109f1c-1b5d-40af-8d81-1e8f6105e5d0/scratch/r3d_compare")
FLY = WORK / "flythrough"
OUT_MV = WORK / "multiview"
OUT_MV.mkdir(parents=True, exist_ok=True)
PANEL_DIR = FLY / "quad_frames"
PANEL_DIR.mkdir(parents=True, exist_ok=True)

def load_ply_xyz_rgb(path: Path):
    with open(path, "rb") as f:
        header = []
        while True:
            ln = f.readline().decode("ascii", errors="ignore").strip()
            header.append(ln)
            if ln == "end_header":
                break
        n_verts = 0
        props = []
        in_vert = False
        for ln in header:
            if ln.startswith("element vertex"):
                n_verts = int(ln.split()[-1])
                in_vert = True
            elif ln.startswith("element ") and not ln.startswith("element vertex"):
                in_vert = False
            elif in_vert and ln.startswith("property"):
                parts = ln.split()
                props.append((parts[1], parts[2]))
        type_map = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1", "int": "i4"}
        dtype = np.dtype([(name, type_map[t]) for t, name in props])
        data = np.fromfile(f, dtype=dtype, count=n_verts)
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=-1).astype(np.float64)
    rgb = np.stack([data["red"], data["green"], data["blue"]], axis=-1).astype(np.uint8)
    return xyz, rgb

def umeyama(X, Y):
    muX, muY = X.mean(0), Y.mean(0)
    Xc, Yc = X - muX, Y - muY
    cov = (Yc.T @ Xc) / len(X)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / max((Xc**2).sum() / len(X), 1e-12)
    return s, R, muY - s * (R @ muX)

def proj_points(xyz, w2c, fx, fy, cx, cy):
    pc = (xyz @ w2c[:3, :3].T) + w2c[:3, 3]
    z = pc[:, 2]
    ok = z > 0.05
    u = fx * (pc[:, 0] / np.where(ok, z, 1.0)) + cx
    v = fy * (pc[:, 1] / np.where(ok, z, 1.0)) + cy
    return u, v, z, ok

def splat_render(xyz, rgb, w2c, W, H, fx, fy, cx, cy, radius=1, bg=(26, 33, 44)):
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:] = bg
    u, v, z, ok = proj_points(xyz, w2c, fx, fy, cx, cy)
    inb = ok & (u >= -radius) & (u < W + radius) & (v >= -radius) & (v < H + radius)
    u, v, z, c = u[inb], v[inb], z[inb].astype(np.float32), rgb[inb]
    order = np.argsort(-z)
    ui = np.round(u[order]).astype(np.int32)
    vi = np.round(v[order]).astype(np.int32)
    ci = c[order]
    if radius <= 0:
        valid = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        img[vi[valid], ui[valid]] = ci[valid]
    else:
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx*dx + dy*dy > radius*radius + (0.6 if radius == 1 else 0.3):
                    continue
                px, py = ui + dx, vi + dy
                valid = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                img[py[valid], px[valid]] = ci[valid]
    return img

# Load scene & camera metadata
orbit_meta = json.loads((WORK / "orbit/transforms_gt.json").read_text(encoding="utf-8"))
fly_meta = json.loads((FLY / "flythrough_poses.json").read_text(encoding="utf-8"))
gs_stats = json.loads((WORK / "gsplat_out/gsplat_flythrough_stats.json").read_text(encoding="utf-8"))

# Align COLMAP (both Sparse & Dense share the exact same coordinate frame!)
cm_sparse = np.load(WORK / "colmap_out/colmap_points.npz")
cm_poses = json.loads((WORK / "colmap_out/colmap_poses.json").read_text(encoding="utf-8"))
src_c = np.array([cm_poses[f["file_name"]]["cam_pos"] for f in orbit_meta["frames"]], np.float64)
dst_c = np.array([f["cam_pos_world"] for f in orbit_meta["frames"]], np.float64)
s_cm, R_cm, t_cm = umeyama(src_c, dst_c)
cm_sparse_xyz = s_cm * (cm_sparse["xyz"].astype(np.float64) @ R_cm.T) + t_cm
cm_sparse_rgb = cm_sparse["rgb"]

fused_ply = WORK / "colmap_dense/fused.ply"
has_dense = fused_ply.exists()
if has_dense:
    d_xyz, d_rgb = load_ply_xyz_rgb(fused_ply)
    # Record full count, subsample cleanly for fast smooth video rendering
    dense_total = len(d_xyz)
    d_xyz_w = s_cm * (d_xyz @ R_cm.T) + t_cm
    rng = np.random.default_rng(7)
    keep = rng.choice(dense_total, size=min(450000, dense_total), replace=False)
    cm_dense_xyz, cm_dense_rgb = d_xyz_w[keep], d_rgb[keep]
    np.savez(WORK / "colmap_dense/colmap_dense_stats.npz", total_points=dense_total)
    (WORK / "colmap_dense/dense_stats.json").write_text(json.dumps({"dense_points_total": dense_total, "saved_points": len(keep)}, indent=2))
    print(f"Loaded REAL COLMAP Dense MVS fused.ply: {dense_total} points (using {len(keep)} for render)")
else:
    dense_total = 0
    print("WARNING: fused.ply not found!")

# Align LingBot-Map
lb = np.load(WORK / "lingbot_out/lingbot_points.npz")
lb_ext = lb["extrinsic"].astype(np.float64)
dst_R = np.array([np.array(f["c2w_opencv"])[:3, :3] for f in orbit_meta["frames"]], np.float64)
H_rot = sum(dst_R[i] @ lb_ext[i, :3, :3].T for i in range(len(dst_c)))
U_r, _, Vt_r = np.linalg.svd(H_rot)
S_r = np.eye(3)
if np.linalg.det(U_r) * np.linalg.det(Vt_r) < 0:
    S_r[2, 2] = -1
R_lb = U_r @ S_r @ Vt_r
rot_src = lb["cam_pos"].astype(np.float64) @ R_lb.T
mu_s, mu_d = rot_src.mean(0), dst_c.mean(0)
sc, dc = rot_src - mu_s, dst_c - mu_d
s_lb = float((sc * dc).sum() / max((sc**2).sum(), 1e-12))
t_lb = mu_d - s_lb * mu_s
lb_xyz = s_lb * (lb["xyz"].astype(np.float64) @ R_lb.T) + t_lb
lb_rgb = lb["rgb"]

# Fonts for crisp quad-video header labels
font_path = "/home/ubuntu/.local/share/fonts/ctex-win/msyhbd.ttc"
font_title = ImageFont.truetype(font_path, 22)
font_sub = ImageFont.truetype("/home/ubuntu/.local/share/fonts/ctex-win/msyh.ttc", 16)

W, H = fly_meta["width"], fly_meta["height"]  # 640 x 360
fx, fy, cx, cy = fly_meta["fx"], fly_meta["fy"], fly_meta["cx"], fly_meta["cy"]
HDR = 42
cw, ch = W * 2, (H + HDR) * 2

def label_tile(tile_arr, title, subtitle, accent):
    im = Image.new("RGB", (W, H + HDR), (248, 250, 252))
    im.paste(Image.fromarray(tile_arr), (0, HDR))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 7, HDR - 1), fill=accent)
    d.text((16, 8), title, font=font_title, fill=(30, 41, 59))
    tw = d.textlength(subtitle, font=font_sub)
    d.text((W - tw - 12, 12), subtitle, font=font_sub, fill=(100, 116, 139))
    return im

# Selected 3 diverse viewpoints for the multi-view textbook figure (960x540 high-res)
key_indices = {
    "right": 22,   # Far-right: sunlit window, radiator, monitor bevel, mug, books, succulent
    "low": 46,     # Extreme low novel angle (worst 3DGS PSNR ~23.1 dB — shows under-desk artifacts honestly!)
    "left": 67,    # Far-left close-up looking across brass lamp & dashboard UI
}
W_hi, H_hi = 960, 540
sx_hi, sy_hi = W_hi / W, H_hi / H

for name, idx in key_indices.items():
    fr = fly_meta["frames"][idx]
    w2c = np.linalg.inv(np.array(fr["c2w_opencv"], np.float64))
    Image.open(FLY / "gt_frames" / fr["file_name"]).resize((W_hi, H_hi), Image.LANCZOS).save(OUT_MV / f"{name}_gt.png")
    Image.open(FLY / "gsplat_frames" / fr["file_name"]).resize((W_hi, H_hi), Image.LANCZOS).save(OUT_MV / f"{name}_gsplat.png")
    Image.fromarray(splat_render(cm_sparse_xyz, cm_sparse_rgb, w2c, W_hi, H_hi, fx*sx_hi, fy*sy_hi, cx*sx_hi, cy*sy_hi, radius=3)).save(OUT_MV / f"{name}_colmap_sparse.png")
    if has_dense:
        Image.fromarray(splat_render(cm_dense_xyz, cm_dense_rgb, w2c, W_hi, H_hi, fx*sx_hi, fy*sy_hi, cx*sx_hi, cy*sy_hi, radius=1)).save(OUT_MV / f"{name}_colmap_dense.png")
    Image.fromarray(splat_render(lb_xyz, lb_rgb, w2c, W_hi, H_hi, fx*sx_hi, fy*sy_hi, cx*sx_hi, cy*sy_hi, radius=1)).save(OUT_MV / f"{name}_lingbot.png")

# Render all 90 frames for the smooth 2x2 flythrough comparison video!
for i, fr in enumerate(fly_meta["frames"]):
    w2c = np.linalg.inv(np.array(fr["c2w_opencv"], np.float64))
    gt = np.array(Image.open(FLY / "gt_frames" / fr["file_name"]).convert("RGB"))
    gs = np.array(Image.open(FLY / "gsplat_frames" / fr["file_name"]).convert("RGB"))
    if has_dense:
        cm_img = splat_render(cm_dense_xyz, cm_dense_rgb, w2c, W, H, fx, fy, cx, cy, radius=1)
        cm_title = "COLMAP 位姿 + ZNCC MVS"
        cm_sub = f"{dense_total/1e6:.2f}M pts · 几何一致融合"
    else:
        cm_img = splat_render(cm_sparse_xyz, cm_sparse_rgb, w2c, W, H, fx, fy, cx, cy, radius=2)
        cm_title = "COLMAP SfM（稀疏点云）"
        cm_sub = f"{len(cm_sparse_xyz):,} pts"
    lb_img = splat_render(lb_xyz, lb_rgb, w2c, W, H, fx, fy, cx, cy, radius=1)

    psnr_i = gs_stats["per_frame_psnr"][i]
    az_i = fr["azimuth_rel_deg"]
    canvas = Image.new("RGB", (cw, ch), (203, 213, 225))
    t0 = label_tile(gt, "Blender 真值（参考场景）", f"Frame {i+1:02d}/90 · az {az_i:+.1f}°", (71, 85, 105))
    t1 = label_tile(cm_img, cm_title, cm_sub, (36, 108, 180))
    t2 = label_tile(lb_img, "LingBot-Map（流式前馈）", "3.02M pts · GCTStream", (14, 116, 144))
    t3 = label_tile(gs, "3DGS（gsplat 渲染）", f"PSNR {psnr_i:.2f} dB · 139.7k GS", (180, 83, 9))
    canvas.paste(t0, (0, 0))
    canvas.paste(t1, (W, 0))
    canvas.paste(t2, (0, H + HDR))
    canvas.paste(t3, (W, H + HDR))
    canvas.save(PANEL_DIR / f"quad_{i:03d}.png")

print("QUAD_FRAMES_DONE:", len(fly_meta["frames"]), "dense_total:", dense_total)
