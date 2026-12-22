import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

WORK = Path("/home/ubuntu/.gemini/antigravity/brain/89109f1c-1b5d-40af-8d81-1e8f6105e5d0/scratch/r3d_compare")
OUT = WORK / "vis"
OUT.mkdir(parents=True, exist_ok=True)

meta = json.loads((WORK / "orbit/transforms_gt.json").read_text(encoding="utf-8"))
W, H = 960, 540
sx, sy = W / meta["width"], H / meta["height"]
fx, fy, cx, cy = meta["fx"] * sx, meta["fy"] * sy, meta["cx"] * sx, meta["cy"] * sy
hero_c2w = np.array(meta["eval_hero"]["c2w_opencv"], dtype=np.float64)
hero_w2c = np.linalg.inv(hero_c2w)

# Elevated overview camera looking at desk center
target = np.array(meta["target_world"], dtype=np.float64)
ov_pos = np.array([1.22, -2.05, 1.05], dtype=np.float64)
fwd = target - ov_pos
fwd /= np.linalg.norm(fwd)
up_ref = np.array([0.0, 0.0, 1.0])
right = np.cross(fwd, up_ref)
right /= np.linalg.norm(right)
down = np.cross(fwd, right)
ov_c2w = np.eye(4)
ov_c2w[:3, 0] = right
ov_c2w[:3, 1] = down
ov_c2w[:3, 2] = fwd
ov_c2w[:3, 3] = ov_pos
ov_w2c = np.linalg.inv(ov_c2w)

def umeyama(X, Y):
    muX, muY = X.mean(0), Y.mean(0)
    Xc, Yc = X - muX, Y - muY
    cov = (Yc.T @ Xc) / len(X)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    varX = (Xc**2).sum() / len(X)
    s = np.trace(np.diag(D) @ S) / max(varX, 1e-12)
    t = muY - s * (R @ muX)
    return s, R, t

def proj_points(xyz, w2c, fx, fy, cx, cy):
    pc = (xyz @ w2c[:3, :3].T) + w2c[:3, 3]
    z = pc[:, 2]
    ok = z > 0.05
    u = fx * (pc[:, 0] / np.where(ok, z, 1.0)) + cx
    v = fy * (pc[:, 1] / np.where(ok, z, 1.0)) + cy
    return u, v, z, ok

def draw_splat_points(xyz, rgb, w2c, radius=1, bg=(24, 28, 36), cam_positions=None, traj_color=(36, 108, 180), frustums=None):
    # Soft dark-slate studio background makes light oak/white/colored points pop sharply!
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:] = bg
    zbuf = np.full((H, W), 1e9, dtype=np.float32)

    u, v, z, ok = proj_points(xyz, w2c, fx, fy, cx, cy)
    inb = ok & (u >= -radius) & (u < W + radius) & (v >= -radius) & (v < H + radius)
    u, v, z, c = u[inb], v[inb], z[inb].astype(np.float32), rgb[inb]
    if c.dtype != np.uint8:
        c = np.clip(c * 255.0, 0, 255).astype(np.uint8)

    # Painter's algorithm (far-to-near) with radius disk for crisp clean rendering
    order = np.argsort(-z)
    ui = np.round(u[order]).astype(np.int32)
    vi = np.round(v[order]).astype(np.int32)
    zi = z[order]
    ci = c[order]

    if radius <= 0:
        valid = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        img[vi[valid], ui[valid]] = ci[valid]
    else:
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy > radius * radius + (0.6 if radius == 1 else 0.3):
                    continue
                px = ui + dx
                py = vi + dy
                valid = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                img[py[valid], px[valid]] = ci[valid]

    pil = Image.fromarray(img)
    drw = ImageDraw.Draw(pil)

    if frustums is not None:
        # Draw small camera frustum wireframes (for sparse SfM visualization)
        s_fr = 0.09
        corners_c = np.array([
            [0, 0, 0],
            [-0.8*s_fr, -0.45*s_fr, s_fr],
            [0.8*s_fr, -0.45*s_fr, s_fr],
            [0.8*s_fr, 0.45*s_fr, s_fr],
            [-0.8*s_fr, 0.45*s_fr, s_fr],
        ])
        edges = [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]
        for c2w_f in frustums[::3]:
            pts_w = (corners_c @ c2w_f[:3, :3].T) + c2w_f[:3, 3]
            fu, fv, fz, fok = proj_points(pts_w, w2c, fx, fy, cx, cy)
            for a, b in edges:
                if fok[a] and fok[b]:
                    drw.line((float(fu[a]), float(fv[a]), float(fu[b]), float(fv[b])), fill=traj_color, width=2)

    if cam_positions is not None and len(cam_positions) > 1:
        cu, cv, cz, cok = proj_points(cam_positions, w2c, fx, fy, cx, cy)
        for i in range(len(cam_positions) - 1):
            if cok[i] and cok[i+1]:
                drw.line((float(cu[i]), float(cv[i]), float(cu[i+1]), float(cv[i+1])), fill=traj_color, width=3)
        for i in range(len(cam_positions)):
            if cok[i]:
                drw.ellipse((cu[i]-3.5, cv[i]-3.5, cu[i]+3.5, cv[i]+3.5), fill=(255, 255, 255), outline=traj_color, width=2)

    return pil

# === 1. COLMAP ===
cm = np.load(WORK / "colmap_out/colmap_points.npz")
cm_poses = json.loads((WORK / "colmap_out/colmap_poses.json").read_text(encoding="utf-8"))
dst_c, src_c, cm_c2ws_raw = [], [], []
for fr in meta["frames"]:
    if fr["file_name"] in cm_poses:
        src_c.append(cm_poses[fr["file_name"]]["cam_pos"])
        dst_c.append(fr["cam_pos_world"])
        cm_c2ws_raw.append(np.array(cm_poses[fr["file_name"]]["c2w"], dtype=np.float64))
src_c, dst_c = np.array(src_c), np.array(dst_c)
s_cm, R_cm, t_cm = umeyama(src_c, dst_c)
cm_xyz = s_cm * (cm["xyz"].astype(np.float64) @ R_cm.T) + t_cm
cm_c2ws = []
for m in cm_c2ws_raw:
    mm = np.eye(4)
    mm[:3, :3] = R_cm @ m[:3, :3]
    mm[:3, 3] = s_cm * (R_cm @ m[:3, 3]) + t_cm
    cm_c2ws.append(mm)
cm_cams = np.array([m[:3, 3] for m in cm_c2ws])
cm_align_mm = np.linalg.norm(cm_cams - dst_c, axis=1).mean() * 1000.0
print(f"COLMAP aligned err: {cm_align_mm:.2f} mm, pts={len(cm_xyz)}")

draw_splat_points(cm_xyz, cm["rgb"], hero_w2c, radius=3, bg=(26, 33, 44)).save(OUT / "colmap_hero.png")
draw_splat_points(cm_xyz, cm["rgb"], ov_w2c, radius=3, bg=(26, 33, 44), cam_positions=cm_cams, traj_color=(72, 168, 255), frustums=cm_c2ws).save(OUT / "colmap_overview.png")

# === 2. LingBot-Map ===
lb = np.load(WORK / "lingbot_out/lingbot_points.npz")
lb_cams_raw = lb["cam_pos"].astype(np.float64)
lb_ext = lb["extrinsic"].astype(np.float64)
dst_all = np.array([fr["cam_pos_world"] for fr in meta["frames"]], dtype=np.float64)
dst_R_all = np.array([np.array(fr["c2w_opencv"], dtype=np.float64)[:3, :3] for fr in meta["frames"]], dtype=np.float64)

# Full SO(3) rotation alignment from camera orientations (eliminates planar flip degeneracy!)
H_rot = sum(dst_R_all[i] @ lb_ext[i, :3, :3].T for i in range(len(dst_all)))
U_r, _, Vt_r = np.linalg.svd(H_rot)
S_r = np.eye(3)
if np.linalg.det(U_r) * np.linalg.det(Vt_r) < 0:
    S_r[2, 2] = -1
R_lb = U_r @ S_r @ Vt_r
# Rotate camera centers, then solve optimal scale s and translation t
rot_src = lb_cams_raw @ R_lb.T
mu_s, mu_d = rot_src.mean(0), dst_all.mean(0)
sc = rot_src - mu_s
dc = dst_all - mu_d
s_lb = float((sc * dc).sum() / max((sc ** 2).sum(), 1e-12))
t_lb = mu_d - s_lb * mu_s

lb_xyz = s_lb * (lb["xyz"].astype(np.float64) @ R_lb.T) + t_lb
lb_cams = s_lb * rot_src + t_lb
lb_align_mm = np.linalg.norm(lb_cams - dst_all, axis=1).mean() * 1000.0
# Also measure mean rotation error (deg)
rot_errs_deg = []
for i in range(len(dst_all)):
    R_pred = R_lb @ lb_ext[i, :3, :3]
    tr = np.clip((np.trace(dst_R_all[i].T @ R_pred) - 1.0) * 0.5, -1.0, 1.0)
    rot_errs_deg.append(float(np.degrees(np.arccos(tr))))
print(f"LingBot-Map aligned err: {lb_align_mm:.2f} mm, rot_err={np.mean(rot_errs_deg):.2f} deg, scale={s_lb:.3f}, pts={len(lb_xyz)}")

draw_splat_points(lb_xyz, lb["rgb"], hero_w2c, radius=1, bg=(26, 33, 44)).save(OUT / "lingbot_hero.png")
draw_splat_points(lb_xyz, lb["rgb"], ov_w2c, radius=1, bg=(26, 33, 44), cam_positions=lb_cams, traj_color=(56, 214, 232)).save(OUT / "lingbot_overview.png")

# Save high-res copies of hero GT & 3DGS
Image.open(WORK / "orbit/eval_hero.png").resize((W, H), Image.LANCZOS).save(OUT / "gt_hero.png")
Image.open(WORK / "gsplat_out/gsplat_hero.png").resize((W, H), Image.LANCZOS).save(OUT / "gsplat_hero.png")
Image.open(WORK / "gsplat_out/gsplat_overview.png").resize((W, H), Image.LANCZOS).save(OUT / "gsplat_overview.png")

align_info = {"colmap_cam_align_mm": round(float(cm_align_mm), 2), "lingbot_cam_align_mm": round(float(lb_align_mm), 2)}
(OUT / "align_stats.json").write_text(json.dumps(align_info, indent=2), encoding="utf-8")
print("RENDER_PC_DONE:", json.dumps(align_info))
