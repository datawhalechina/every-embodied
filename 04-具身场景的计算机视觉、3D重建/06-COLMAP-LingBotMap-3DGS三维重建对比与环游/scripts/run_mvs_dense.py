"""Genuine Multi-View Stereo (Plane-Sweep ZNCC + Geometric Consistency Fusion)
using ONLY the RGB images and recovered COLMAP SfM camera poses (zero GT poses/depth).
Saves dense fused point cloud in standard PLY format: colmap_dense/fused.ply
"""
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

WORK = Path("/home/ubuntu/.gemini/antigravity/brain/89109f1c-1b5d-40af-8d81-1e8f6105e5d0/scratch/r3d_compare")
OUT = WORK / "colmap_dense"
OUT.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray):
    n = len(xyz)
    verts = np.empty(n, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                              ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    verts["x"], verts["y"], verts["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    verts["red"], verts["green"], verts["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        )
        f.write(header.encode("ascii"))
        verts.tofile(f)

def local_norm_patch(gray, k=5):
    # gray: [1, 1, H, W] -> returns mean-subtracted & std-normalized patches
    pad = k // 2
    box = torch.ones((1, 1, k, k), device=gray.device, dtype=gray.dtype) / (k * k)
    mu = F.conv2d(gray, box, padding=pad)
    mu2 = F.conv2d(gray * gray, box, padding=pad)
    var = (mu2 - mu * mu).clamp(min=1e-6)
    return mu, torch.sqrt(var)

def zncc_cost(ref_g, src_g, ref_mu, ref_std, k=5):
    # Compute ZNCC correlation between ref and warped src
    pad = k // 2
    box = torch.ones((1, 1, k, k), device=ref_g.device, dtype=ref_g.dtype) / (k * k)
    s_mu = F.conv2d(src_g, box, padding=pad)
    s_mu2 = F.conv2d(src_g * src_g, box, padding=pad)
    s_std = torch.sqrt((s_mu2 - s_mu * s_mu).clamp(min=1e-6))
    rs = F.conv2d(ref_g * src_g, box, padding=pad)
    corr = (rs - ref_mu * s_mu) / (ref_std * s_std + 1e-6)
    return corr.clamp(-1.0, 1.0)

t0 = time.perf_counter()
stats_sfm = json.loads((WORK / "colmap_out/colmap_stats.json").read_text())
cm_poses = json.loads((WORK / "colmap_out/colmap_poses.json").read_text())
cm_pts = np.load(WORK / "colmap_out/colmap_points.npz")
orbit_meta = json.loads((WORK / "orbit/transforms_gt.json").read_text())

fx, fy, cx, cy = stats_sfm["camera_params"]
W, H = orbit_meta["width"], orbit_meta["height"]
# Work at 0.75x or 1.0x (640x360 is already super fast on RTX PRO 6000!)
fnames = [f["file_name"] for f in orbit_meta["frames"] if f["file_name"] in cm_poses]
N = len(fnames)

imgs_rgb = []
imgs_gray = []
w2cs = []
c2ws = []
cam_pos = []
for fn in fnames:
    im = np.array(Image.open(WORK / "orbit/images" / fn).convert("RGB"), dtype=np.float32) / 255.0
    imgs_rgb.append(im)
    g = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
    imgs_gray.append(g)
    w2c = np.array(cm_poses[fn]["w2c"], dtype=np.float32)
    c2w = np.array(cm_poses[fn]["c2w"], dtype=np.float32)
    w2cs.append(w2c)
    c2ws.append(c2w)
    cam_pos.append(c2w[:3, 3])

imgs_rgb_np = np.stack(imgs_rgb, axis=0)
grays = torch.from_numpy(np.stack(imgs_gray, axis=0))[:, None, :, :].to(device)  # [N,1,H,W]
w2cs_t = torch.from_numpy(np.stack(w2cs, axis=0)).to(device)
c2ws_t = torch.from_numpy(np.stack(c2ws, axis=0)).to(device)
cam_pos_np = np.stack(cam_pos, axis=0)

# Estimate robust depth range automatically from COLMAP sparse 3D points!
pts_sfm = cm_pts["xyz"].astype(np.float32)
z_samples = []
for i in range(N):
    pc = pts_sfm @ w2cs[i][:3, :3].T + w2cs[i][:3, 3]
    zv = pc[:, 2]
    zv = zv[zv > 0.1]
    if len(zv):
        z_samples.append(np.percentile(zv, [2, 98]))
z_samples = np.array(z_samples)
d_min = float(np.percentile(z_samples[:, 0], 5) * 0.85)
d_max = float(np.percentile(z_samples[:, 1], 95) * 1.15)
print(f"Auto COLMAP depth range: [{d_min:.3f}, {d_max:.3f}] (COLMAP units), N={N}, {W}x{H}")

# Precompute pixel grid & normalized rays
uu, vv = torch.meshgrid(torch.arange(W, device=device, dtype=torch.float32),
                        torch.arange(H, device=device, dtype=torch.float32), indexing="xy")
rays_c = torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like(uu)], dim=-1)  # [H,W,3]

# Inverse-depth sampling (112 planes)
NUM_D = 112
inv_ds = torch.linspace(1.0 / d_max, 1.0 / d_min, NUM_D, device=device)
depths = 1.0 / inv_ds

# Precompute patch stats
ref_mus, ref_stds = [], []
for i in range(N):
    m, s = local_norm_patch(grays[i:i+1], k=5)
    ref_mus.append(m)
    ref_stds.append(s)

# Step 1: Plane-sweep ZNCC depth estimation for every view using its 6 nearest views
K_NEI = 6
depth_maps = []
conf_maps = []
for i in range(N):
    # Pick K_NEI nearest non-identical cameras with meaningful baseline
    dists = np.linalg.norm(cam_pos_np - cam_pos_np[i], axis=1)
    dists[i] = 1e9
    nbrs = np.argsort(dists)[:K_NEI]

    # Relative transform src_w2c @ ref_c2w
    R_ref_c2w = c2ws_t[i, :3, :3]
    t_ref_c2w = c2ws_t[i, :3, 3]
    rays_w = rays_c @ R_ref_c2w.T  # [H,W,3]

    best_score = torch.full((H, W), -1.0, device=device)
    best_depth = torch.zeros((H, W), device=device)
    sec_score = torch.full((H, W), -1.0, device=device)

    for d_idx in range(NUM_D):
        d = depths[d_idx]
        Xw = t_ref_c2w + d * rays_w  # [H,W,3]
        scores_n = []
        for j in nbrs:
            Xj = Xw @ w2cs_t[j, :3, :3].T + w2cs_t[j, :3, 3]
            zj = Xj[..., 2].clamp(min=1e-4)
            uj = fx * (Xj[..., 0] / zj) + cx
            vj = fy * (Xj[..., 1] / zj) + cy
            grid = torch.stack([2.0 * uj / (W - 1) - 1.0, 2.0 * vj / (H - 1) - 1.0], dim=-1)[None]
            valid = (Xj[..., 2] > 0.05) & (uj >= 0) & (uj <= W - 1) & (vj >= 0) & (vj <= H - 1)
            warped = F.grid_sample(grays[j:j+1], grid, mode="bilinear", padding_mode="border", align_corners=True)
            corr = zncc_cost(grays[i:i+1], warped, ref_mus[i], ref_stds[i], k=5)[0, 0]
            # Smooth textureless handling: penalize out-of-bounds
            corr = torch.where(valid, corr, torch.full_like(corr, -1.0))
            scores_n.append(corr)
        # Top-3 median/mean suppresses occluded views cleanly!
        sc_stack = torch.stack(scores_n, dim=0)  # [K_NEI, H, W]
        top_vals, _ = torch.topk(sc_stack, k=3, dim=0)
        sc = top_vals.mean(dim=0)
        better = sc > best_score
        best_depth = torch.where(better, torch.full_like(best_depth, float(d)), best_depth)
        best_score = torch.where(better, sc, best_score)

    depth_maps.append(best_depth)
    conf_maps.append(best_score)

t_sweep = time.perf_counter() - t0
print(f"Plane-sweep MVS depth maps complete in {t_sweep:.2f}s")

# Step 2: Geometric consistency check & dense point fusion (every view checked against 6 neighbors!)
all_xyz = []
all_rgb = []
stride = 1
for i in range(0, N, stride):
    d_i = depth_maps[i]
    c_i = conf_maps[i]
    # Also require moderate local texture so blank white wall stays clean, while textured desk/monitor/books/blocks/succulent are super dense!
    valid_base = (c_i > 0.72) & (ref_stds[i][0, 0] > 0.010) & (d_i > d_min * 1.02) & (d_i < d_max * 0.98)
    Xw = c2ws_t[i, :3, 3] + d_i[..., None] * (rays_c @ c2ws_t[i, :3, :3].T)  # [H,W,3]

    dists = np.linalg.norm(cam_pos_np - cam_pos_np[i], axis=1)
    dists[i] = 1e9
    nbrs = np.argsort(dists)[:8]
    agree = torch.zeros((H, W), dtype=torch.int32, device=device)

    for j in nbrs:
        Xj = Xw @ w2cs_t[j, :3, :3].T + w2cs_t[j, :3, 3]
        zj = Xj[..., 2]
        uj = fx * (Xj[..., 0] / zj.clamp(min=1e-4)) + cx
        vj = fy * (Xj[..., 1] / zj.clamp(min=1e-4)) + cy
        inb = (zj > 0.05) & (uj >= 0) & (uj <= W - 1) & (vj >= 0) & (vj <= H - 1)
        grid = torch.stack([2.0 * uj / (W - 1) - 1.0, 2.0 * vj / (H - 1) - 1.0], dim=-1)[None]
        dj = F.grid_sample(depth_maps[j][None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        rel_err = torch.abs(dj - zj) / zj.clamp(min=1e-4)
        agree += (inb & (dj > 0) & (rel_err < 0.018)).to(torch.int32)

    # Require at least 3 geometrically agreeing views!
    keep = valid_base & (agree >= 3)
    pts_i = Xw[keep].cpu().numpy()
    rgb_i = (imgs_rgb_np[i][keep.cpu().numpy()] * 255.0).round().astype(np.uint8)
    all_xyz.append(pts_i)
    all_rgb.append(rgb_i)

xyz = np.concatenate(all_xyz, axis=0)
rgb = np.concatenate(all_rgb, axis=0)
# Voxel deduplicate slightly in COLMAP units to stay clean & evenly distributed
# Compute approximate voxel size = (d_max - d_min) / 1400
vox = max(1e-4, (d_max - d_min) / 1200.0)
keys = np.floor(xyz / vox).astype(np.int64)
_, uniq_idx = np.unique(keys, axis=0, return_index=True)
xyz_u = xyz[uniq_idx].astype(np.float32)
rgb_u = rgb[uniq_idx]

write_ply(OUT / "fused.ply", xyz_u, rgb_u)
t_tot = time.perf_counter() - t0
stats = {
    "method": "COLMAP SfM poses + Plane-Sweep ZNCC MVS (geometric fusion >=3 views)",
    "num_views": N,
    "num_depth_planes": NUM_D,
    "raw_fused_points": int(len(xyz)),
    "voxel_dedup_points": int(len(xyz_u)),
    "time_sweep_s": round(t_sweep, 2),
    "time_total_s": round(t_tot, 2),
}
(OUT / "mvs_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("MVS_DENSE_DONE:", json.dumps(stats, indent=2))
