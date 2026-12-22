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
FLY_GS = WORK / "flythrough/gsplat_frames"
FLY_GS.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

def ssim_fn(img1, img2, window_size=11):
    C1, C2 = 0.01**2, 0.03**2
    coords = torch.arange(window_size, dtype=torch.float32, device=img1.device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * 1.5**2))
    g = g / g.sum()
    w2d = (g[:, None] * g[None, :])[None, None, :, :].repeat(3, 1, 1, 1)
    pad = window_size // 2
    mu1 = F.conv2d(img1, w2d, padding=pad, groups=3)
    mu2 = F.conv2d(img2, w2d, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1 * mu2
    s1 = F.conv2d(img1 * img1, w2d, padding=pad, groups=3) - mu1_sq
    s2 = F.conv2d(img2 * img2, w2d, padding=pad, groups=3) - mu2_sq
    s12 = F.conv2d(img1 * img2, w2d, padding=pad, groups=3) - mu1_mu2
    return (((2 * mu1_mu2 + C1) * (2 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))).mean()

meta = json.loads((WORK / "orbit/transforms_gt.json").read_text(encoding="utf-8"))
W, H = meta["width"], meta["height"]
K = torch.tensor([[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1]], dtype=torch.float32, device=device)

train_imgs, train_w2c = [], []
for fr in meta["frames"]:
    im = np.array(Image.open(WORK / "orbit/images" / fr["file_name"]).convert("RGB"), dtype=np.float32) / 255.0
    train_imgs.append(torch.from_numpy(im).to(device))
    train_w2c.append(torch.from_numpy(np.linalg.inv(np.array(fr["c2w_opencv"], dtype=np.float32))).to(device))

cm_pts = np.load(WORK / "colmap_out/colmap_points.npz")
cm_poses = json.loads((WORK / "colmap_out/colmap_poses.json").read_text(encoding="utf-8"))
src_c, dst_c = [], []
for fr in meta["frames"]:
    if fr["file_name"] in cm_poses:
        src_c.append(cm_poses[fr["file_name"]]["cam_pos"])
        dst_c.append(fr["cam_pos_world"])
src_c, dst_c = np.array(src_c, np.float64), np.array(dst_c, np.float64)

def umeyama(X, Y):
    muX, muY = X.mean(0), Y.mean(0)
    Xc, Yc = X - muX, Y - muY
    cov = (Yc.T @ Xc) / len(X)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / ((Xc**2).sum() / len(X))
    return s, R, muY - s * (R @ muX)

s_a, R_a, t_a = umeyama(src_c, dst_c)
init_xyz = (s_a * (cm_pts["xyz"].astype(np.float64) @ R_a.T) + t_a).astype(np.float32)
init_rgb = cm_pts["rgb"].astype(np.float32) / 255.0

N_pts = len(init_xyz)
means = torch.tensor(init_xyz, dtype=torch.float32, device=device)
dmat = torch.cdist(means, means)
topk_d, _ = torch.topk(dmat, k=4, dim=1, largest=False)
avg_dist = topk_d[:, 1:].mean(dim=1).clamp(0.003, 0.15)
scales = torch.log(avg_dist[:, None].repeat(1, 3))
quats = torch.zeros((N_pts, 4), dtype=torch.float32, device=device); quats[:, 0] = 1.0
opacities = torch.logit(torch.full((N_pts,), 0.25, dtype=torch.float32, device=device))

sh_degree = 3
C0 = 0.28209479177387814
sh0 = torch.zeros((N_pts, 1, 3), dtype=torch.float32, device=device)
sh0[:, 0, :] = (torch.tensor(init_rgb, dtype=torch.float32, device=device) - 0.5) / C0
shN = torch.zeros((N_pts, (sh_degree + 1)**2 - 1, 3), dtype=torch.float32, device=device)

params = torch.nn.ParameterDict({
    "means": torch.nn.Parameter(means), "scales": torch.nn.Parameter(scales),
    "quats": torch.nn.Parameter(quats), "opacities": torch.nn.Parameter(opacities),
    "sh0": torch.nn.Parameter(sh0), "shN": torch.nn.Parameter(shN),
})
scene_scale = float(np.linalg.norm(dst_c - dst_c.mean(0), axis=1).max()) * 1.1
lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20.0}
optimizers = {k: torch.optim.Adam([{"params": [params[k]], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
strategy = DefaultStrategy(
    prune_opa=0.005, grow_grad2d=0.0002, grow_scale3d=0.01, prune_scale3d=0.1,
    refine_start_iter=300, refine_stop_iter=3200, refine_every=100, reset_every=1500, absgrad=False, verbose=False,
)
state = strategy.initialize_state(scene_scale=scene_scale)

rng = np.random.default_rng(42)
bg = torch.tensor([0.75, 0.75, 0.73], dtype=torch.float32, device=device)
MAX_STEPS = 4500
t0 = time.perf_counter()
for step in range(MAX_STEPS):
    idx = int(rng.integers(0, len(train_imgs)))
    gt, w2c = train_imgs[idx], train_w2c[idx][None]
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    renders, _, info = gsplat.rasterization(
        means=params["means"], quats=F.normalize(params["quats"], dim=-1),
        scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
        colors=colors, viewmats=w2c, Ks=K[None], width=W, height=H,
        sh_degree=min(sh_degree, step // 800), backgrounds=bg[None], packed=False,
    )
    strategy.step_pre_backward(params=params, optimizers=optimizers, state=state, step=step, info=info)
    pred = renders[0].clamp(0, 1)
    loss = 0.8 * F.l1_loss(pred, gt) + 0.2 * (1.0 - ssim_fn(pred.permute(2,0,1)[None], gt.permute(2,0,1)[None]))
    loss.backward()
    for opt in optimizers.values():
        opt.step(); opt.zero_grad(set_to_none=True)
    optimizers["means"].param_groups[0]["lr"] = lrs["means"] * (0.05 ** (step / MAX_STEPS))
    strategy.step_post_backward(params=params, optimizers=optimizers, state=state, step=step, info=info, packed=False)
    if (step + 1) % 1500 == 0:
        print(f"step {step+1}/{MAX_STEPS} loss={loss.item():.4f} n_gs={len(params['means'])}")
train_s = time.perf_counter() - t0

# Render ALL 90 flythrough views and evaluate PSNR/SSIM vs GT!
fly_meta = json.loads((WORK / "flythrough/flythrough_poses.json").read_text(encoding="utf-8"))
psnrs, ssims = [], []
with torch.no_grad():
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    quats_n = F.normalize(params["quats"], dim=-1)
    scales_e = torch.exp(params["scales"])
    opas_s = torch.sigmoid(params["opacities"])
    for fr in fly_meta["frames"]:
        w2c = torch.from_numpy(np.linalg.inv(np.array(fr["c2w_opencv"], np.float32))).to(device)[None]
        renders, _, _ = gsplat.rasterization(
            means=params["means"], quats=quats_n, scales=scales_e, opacities=opas_s,
            colors=colors, viewmats=w2c, Ks=K[None], width=W, height=H,
            sh_degree=sh_degree, backgrounds=bg[None], packed=False,
        )
        pred = renders[0].clamp(0, 1)
        gt_np = np.array(Image.open(WORK / "flythrough/gt_frames" / fr["file_name"]).convert("RGB"), dtype=np.float32) / 255.0
        gt = torch.from_numpy(gt_np).to(device)
        mse = F.mse_loss(pred, gt).item()
        p = -10.0 * math.log10(max(mse, 1e-10))
        s = float(ssim_fn(pred.permute(2,0,1)[None], gt.permute(2,0,1)[None]).item())
        psnrs.append(round(p, 2)); ssims.append(round(s, 4))
        Image.fromarray((pred.cpu().numpy() * 255.0).round().astype(np.uint8)).save(FLY_GS / fr["file_name"])

res = {
    "train_time_s": round(train_s, 2),
    "final_num_gaussians": int(len(params["means"])),
    "flythrough_frames": len(psnrs),
    "psnr_mean_db": round(float(np.mean(psnrs)), 2),
    "psnr_min_db": round(float(np.min(psnrs)), 2),
    "psnr_max_db": round(float(np.max(psnrs)), 2),
    "psnr_min_frame": int(np.argmin(psnrs)),
    "psnr_max_frame": int(np.argmax(psnrs)),
    "ssim_mean": round(float(np.mean(ssims)), 4),
    "per_frame_psnr": psnrs,
    "per_frame_ssim": ssims,
}
(OUT_DIR / "gsplat_flythrough_stats.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("GSPLAT_FLY_DONE:", {k: v for k, v in res.items() if not k.startswith("per_frame")})
