import json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import gsplat
from gsplat.strategy import DefaultStrategy

WORK = Path("/home/ubuntu/.gemini/antigravity/brain/89109f1c-1b5d-40af-8d81-1e8f6105e5d0/scratch/r3d_compare")
OUT_DIR = WORK / "gsplat_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

def ssim_loss_fn(img1, img2, window_size=11):
    # img1, img2: [1, 3, H, W] in [0, 1]
    C1, C2 = 0.01**2, 0.03**2
    coords = torch.arange(window_size, dtype=torch.float32, device=img1.device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * 1.5**2))
    g = g / g.sum()
    w2d = (g[:, None] * g[None, :])[None, None, :, :].repeat(3, 1, 1, 1)
    pad = window_size // 2
    mu1 = F.conv2d(img1, w2d, padding=pad, groups=3)
    mu2 = F.conv2d(img2, w2d, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, w2d, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, w2d, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, w2d, padding=pad, groups=3) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

meta = json.loads((WORK / "orbit/transforms_gt.json").read_text(encoding="utf-8"))
W, H = meta["width"], meta["height"]
fx, fy, cx, cy = meta["fx"], meta["fy"], meta["cx"], meta["cy"]
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=device)

# Load GT poses & images (aligned cleanly to COLMAP-free world coordinates for exact held-out hero eval!)
train_imgs = []
train_w2c = []
for fr in meta["frames"]:
    im = np.array(Image.open(WORK / "orbit/images" / fr["file_name"]).convert("RGB"), dtype=np.float32) / 255.0
    train_imgs.append(torch.from_numpy(im).to(device))
    c2w = np.array(fr["c2w_opencv"], dtype=np.float32)
    train_w2c.append(torch.from_numpy(np.linalg.inv(c2w)).to(device))

hero_gt_np = np.array(Image.open(WORK / "orbit/eval_hero.png").convert("RGB"), dtype=np.float32) / 255.0
hero_gt = torch.from_numpy(hero_gt_np).to(device)
hero_w2c = torch.from_numpy(np.linalg.inv(np.array(meta["eval_hero"]["c2w_opencv"], dtype=np.float32))).to(device)

# Initialize from COLMAP sparse points aligned to GT world frame via Umeyama similarity transform!
cm_pts = np.load(WORK / "colmap_out/colmap_points.npz")
cm_poses = json.loads((WORK / "colmap_out/colmap_poses.json").read_text(encoding="utf-8"))
src_c = []
dst_c = []
for fr in meta["frames"]:
    if fr["file_name"] in cm_poses:
        src_c.append(cm_poses[fr["file_name"]]["cam_pos"])
        dst_c.append(fr["cam_pos_world"])
src_c = np.array(src_c, dtype=np.float64)
dst_c = np.array(dst_c, dtype=np.float64)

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
    s = np.trace(np.diag(D) @ S) / varX
    t = muY - s * (R @ muX)
    return s, R, t

s_align, R_align, t_align = umeyama(src_c, dst_c)
init_xyz = (s_align * (cm_pts["xyz"].astype(np.float64) @ R_align.T) + t_align).astype(np.float32)
init_rgb = cm_pts["rgb"].astype(np.float32) / 255.0
align_err = np.linalg.norm((s_align * (src_c @ R_align.T) + t_align) - dst_c, axis=1).mean()
print(f"COLMAP->GT Umeyama aligned {len(src_c)} cams (mean err {align_err*1000:.2f} mm), init_pts={len(init_xyz)}")

# Add gentle bounding filler points if sparse count is small
rng = np.random.default_rng(42)
N_pts = len(init_xyz)
means = torch.tensor(init_xyz, dtype=torch.float32, device=device)
# KNN initial scales on GPU (no scipy needed)
dmat = torch.cdist(means, means)
topk_d, _ = torch.topk(dmat, k=4, dim=1, largest=False)
avg_dist = topk_d[:, 1:].mean(dim=1).clamp(0.003, 0.15)
scales = torch.log(avg_dist[:, None].repeat(1, 3))
quats = torch.zeros((N_pts, 4), dtype=torch.float32, device=device)
quats[:, 0] = 1.0
opacities = torch.logit(torch.full((N_pts,), 0.25, dtype=torch.float32, device=device))

# SH degree 3 (16 coeffs)
sh_degree = 3
C0 = 0.28209479177387814
sh0 = torch.zeros((N_pts, 1, 3), dtype=torch.float32, device=device)
sh0[:, 0, :] = (torch.tensor(init_rgb, dtype=torch.float32, device=device) - 0.5) / C0
shN = torch.zeros((N_pts, (sh_degree + 1) ** 2 - 1, 3), dtype=torch.float32, device=device)

params = torch.nn.ParameterDict({
    "means": torch.nn.Parameter(means),
    "scales": torch.nn.Parameter(scales),
    "quats": torch.nn.Parameter(quats),
    "opacities": torch.nn.Parameter(opacities),
    "sh0": torch.nn.Parameter(sh0),
    "shN": torch.nn.Parameter(shN),
})

scene_scale = float(np.linalg.norm(dst_c - dst_c.mean(0), axis=1).max()) * 1.1
lrs = {
    "means": 1.6e-4 * scene_scale,
    "scales": 5e-3,
    "quats": 1e-3,
    "opacities": 5e-2,
    "sh0": 2.5e-3,
    "shN": 2.5e-3 / 20.0,
}
optimizers = {
    k: torch.optim.Adam([{"params": [params[k]], "lr": lrs[k], "name": k}], eps=1e-15)
    for k in params
}

strategy = DefaultStrategy(
    prune_opa=0.005,
    grow_grad2d=0.0002,
    grow_scale3d=0.01,
    prune_scale3d=0.1,
    refine_start_iter=300,
    refine_stop_iter=3200,
    refine_every=100,
    reset_every=1500,
    absgrad=False,
    verbose=False,
)
strategy_state = strategy.initialize_state(scene_scale=scene_scale)

MAX_STEPS = 4500
t0 = time.perf_counter()
bg = torch.tensor([0.75, 0.75, 0.73], dtype=torch.float32, device=device)

for step in range(MAX_STEPS):
    idx = int(rng.integers(0, len(train_imgs)))
    gt = train_imgs[idx]
    w2c = train_w2c[idx][None, :, :]
    sh_deg_cur = min(sh_degree, step // 800)
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    renders, alphas, info = gsplat.rasterization(
        means=params["means"],
        quats=F.normalize(params["quats"], dim=-1),
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]),
        colors=colors,
        viewmats=w2c,
        Ks=K[None, :, :],
        width=W,
        height=H,
        sh_degree=sh_deg_cur,
        backgrounds=bg[None, :],
        packed=False,
    )
    strategy.step_pre_backward(params=params, optimizers=optimizers, state=strategy_state, step=step, info=info)
    pred = renders[0].clamp(0, 1)
    l1 = F.l1_loss(pred, gt)
    ssim_val = ssim_loss_fn(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
    loss = 0.8 * l1 + 0.2 * (1.0 - ssim_val)
    loss.backward()
    for opt in optimizers.values():
        opt.step()
        opt.zero_grad(set_to_none=True)
    # Cosine-ish lr decay for means
    optimizers["means"].param_groups[0]["lr"] = lrs["means"] * (0.05 ** (step / MAX_STEPS))
    strategy.step_post_backward(params=params, optimizers=optimizers, state=strategy_state, step=step, info=info, packed=False)

    if (step + 1) % 1000 == 0 or step == MAX_STEPS - 1:
        psnr_tr = -10.0 * torch.log10(F.mse_loss(pred, gt)).item()
        print(f"step {step+1}/{MAX_STEPS}  loss={loss.item():.4f}  psnr_tr={psnr_tr:.2f}dB  n_gs={len(params['means'])}")

train_time = time.perf_counter() - t0

# Eval on held-out hero view + measure FPS
with torch.no_grad():
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    # warmup
    for _ in range(10):
        gsplat.rasterization(
            means=params["means"], quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
            colors=colors, viewmats=hero_w2c[None], Ks=K[None], width=W, height=H,
            sh_degree=sh_degree, backgrounds=bg[None], packed=False,
        )
    torch.cuda.synchronize()
    tf0 = time.perf_counter()
    for _ in range(100):
        renders, _, _ = gsplat.rasterization(
            means=params["means"], quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
            colors=colors, viewmats=hero_w2c[None], Ks=K[None], width=W, height=H,
            sh_degree=sh_degree, backgrounds=bg[None], packed=False,
        )
    torch.cuda.synchronize()
    fps = 100.0 / (time.perf_counter() - tf0)
    pred_hero = renders[0].clamp(0, 1)
    mse = F.mse_loss(pred_hero, hero_gt).item()
    psnr_hero = -10.0 * math.log10(max(mse, 1e-10))
    ssim_hero = float(ssim_loss_fn(pred_hero.permute(2, 0, 1)[None], hero_gt.permute(2, 0, 1)[None]).item())
    Image.fromarray((pred_hero.cpu().numpy() * 255.0).round().astype(np.uint8)).save(OUT_DIR / "gsplat_hero.png")

    # Also render a slightly elevated novel angle to prove real 3D consistency
    # Use frame_27 pose shifted up slightly
    p27 = np.array(meta["frames"][27]["c2w_opencv"], dtype=np.float32)
    p27[:3, 3] += np.array([0.12, -0.18, 0.14], dtype=np.float32)
    renders_ov, _, _ = gsplat.rasterization(
        means=params["means"], quats=F.normalize(params["quats"], dim=-1),
        scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
        colors=colors, viewmats=torch.from_numpy(np.linalg.inv(p27)).to(device)[None], Ks=K[None], width=W, height=H,
        sh_degree=sh_degree, backgrounds=bg[None], packed=False,
    )
    Image.fromarray((renders_ov[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)).save(OUT_DIR / "gsplat_overview.png")

    # Save subsampled gaussian centers & RGB for inspection
    idx_s = np.random.default_rng(0).choice(len(params["means"]), size=min(150000, len(params["means"])), replace=False)
    np.savez(OUT_DIR / "gsplat_centers.npz",
             xyz=params["means"].detach().cpu().numpy()[idx_s],
             rgb=(params["sh0"].detach().cpu().numpy()[idx_s, 0, :] * C0 + 0.5).clip(0, 1))

stats = {
    "gsplat_version": gsplat.__version__,
    "steps": MAX_STEPS,
    "init_points_from_colmap": N_pts,
    "final_num_gaussians": int(len(params["means"])),
    "colmap_to_gt_align_err_mm": round(float(align_err * 1000.0), 2),
    "train_time_s": round(train_time, 2),
    "eval_hero_psnr_db": round(psnr_hero, 2),
    "eval_hero_ssim": round(ssim_hero, 4),
    "render_fps_640x360": round(fps, 1),
}
(OUT_DIR / "gsplat_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("GSPLAT_DONE:", json.dumps(stats, indent=2))
