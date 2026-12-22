import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

LB_ROOT = "/home/ubuntu/Documents/01Proj/03lingbot-map"
sys.path.insert(0, LB_ROOT)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from demo import load_images, load_model, postprocess, prepare_for_visualization

WORK = Path("/home/ubuntu/.gemini/antigravity/brain/89109f1c-1b5d-40af-8d81-1e8f6105e5d0/scratch/r3d_compare")
OUT_DIR = WORK / "lingbot_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

args = argparse.Namespace(
    image_folder=str(WORK / "orbit/images"),
    video_path=None,
    fps=10,
    image_ext=".png",
    first_k=None,
    stride=1,
    rotate_clockwise_90=False,
    model_path=f"{LB_ROOT}/checkpoints/lingbot-map-long.pt",
    image_size=518,
    patch_size=14,
    mode="streaming",
    enable_3d_rope=False,
    max_frame_num=320,
    num_scale_frames=4,
    keyframe_interval=1,
    kv_cache_sliding_window=320,
    camera_num_iterations=4,
    use_sdpa=True,
    compile=False,
    offload_to_cpu=False,
)

device = torch.device("cuda")
images, paths, _ = load_images(
    image_folder=args.image_folder,
    image_ext=args.image_ext,
    image_size=args.image_size,
    patch_size=args.patch_size,
)
print(f"Loaded {len(paths)} frames, tensor shape={tuple(images.shape)}")

model = load_model(args, device)
images_gpu = images.to(device, non_blocking=True)
dtype = torch.bfloat16

# Warmup minimal? Run directly and time end-to-end streaming inference
torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
    preds = model.inference_streaming(
        images_gpu,
        num_scale_frames=args.num_scale_frames,
        keyframe_interval=args.keyframe_interval,
    )
torch.cuda.synchronize()
t_infer = time.perf_counter() - t0

preds, images_cpu = postprocess(preds, images_gpu)
vis = prepare_for_visualization(preds, images_cpu)

# Extract world points (or unproject from depth + intrinsic + extrinsic), colors, confidence, and camera centers
print("vis keys:", list(vis.keys()))
for k, v in vis.items():
    if hasattr(v, "shape"):
        print(f"  {k}: shape={v.shape} dtype={v.dtype}")

imgs = vis["images"]
if imgs.ndim == 4 and imgs.shape[1] == 3 and imgs.shape[-1] != 3:
    imgs = np.transpose(imgs, (0, 2, 3, 1))
ext = vis["extrinsic"]  # (S, 3, 4) c2w
intr = vis["intrinsic"]  # (S, 3, 3)

if "world_points" in vis:
    wp = vis["world_points"]
    wconf = vis.get("world_points_conf", np.ones(wp.shape[:-1], dtype=np.float32))
else:
    depth = vis["depth"]
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    elif depth.ndim == 4 and depth.shape[1] == 1:
        depth = depth[:, 0]
    wconf = vis.get("depth_conf", np.ones_like(depth, dtype=np.float32))
    if wconf.ndim == 4 and wconf.shape[-1] == 1:
        wconf = wconf[..., 0]
    S, H_d, W_d = depth.shape
    uu, vv = np.meshgrid(np.arange(W_d, dtype=np.float32), np.arange(H_d, dtype=np.float32))
    wp = np.zeros((S, H_d, W_d, 3), dtype=np.float32)
    ext_c2w = np.zeros((S, 3, 4), dtype=np.float32)
    for i in range(S):
        M = np.eye(4, dtype=np.float64)
        M[:3, :4] = ext[i]
        M_c2w = np.linalg.inv(M)
        ext_c2w[i] = M_c2w[:3, :4].astype(np.float32)
        K_i = intr[i]
        fx_i, fy_i, cx_i, cy_i = K_i[0, 0], K_i[1, 1], K_i[0, 2], K_i[1, 2]
        z = depth[i]
        xc = (uu - cx_i) * z / fx_i
        yc = (vv - cy_i) * z / fy_i
        pc = np.stack([xc, yc, z], axis=-1)  # (H, W, 3)
        R_i = M_c2w[:3, :3].astype(np.float32)
        t_i = M_c2w[:3, 3].astype(np.float32)
        wp[i] = pc @ R_i.T + t_i
    ext = ext_c2w

print(f"Shapes: wp={wp.shape}, wconf={wconf.shape}, imgs={imgs.shape}, ext={ext.shape}")

# Keep high-confidence points & subsample cleanly for sharp rendering
thr = float(np.percentile(wconf, 45))
mask = (wconf >= thr) & np.isfinite(wp).all(axis=-1)
pts_all = wp[mask].reshape(-1, 3)
cols_all = imgs[mask].reshape(-1, 3)
if cols_all.max() > 1.5:
    cols_all = cols_all / 255.0
cols_all = np.clip(cols_all, 0.0, 1.0)

total_valid = int(len(pts_all))
rng = np.random.default_rng(42)
keep = rng.choice(total_valid, size=min(350000, total_valid), replace=False)
pts_sub = pts_all[keep].astype(np.float32)
cols_sub = (cols_all[keep] * 255.0).round().astype(np.uint8)

cam_pos = ext[:, :3, 3].astype(np.float32)

np.savez(OUT_DIR / "lingbot_points.npz", xyz=pts_sub, rgb=cols_sub, cam_pos=cam_pos, extrinsic=ext.astype(np.float32))
stats = {
    "model": "lingbot-map-long.pt (GCTStream)",
    "num_frames": int(len(paths)),
    "input_res": [int(images.shape[-1]), int(images.shape[-2])],
    "infer_time_s": round(t_infer, 2),
    "infer_fps": round(len(paths) / max(t_infer, 1e-6), 2),
    "total_valid_points": total_valid,
    "saved_points": int(len(pts_sub)),
    "conf_p25_threshold": round(thr, 3),
}
(OUT_DIR / "lingbot_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("LINGBOT_DONE:", json.dumps(stats, indent=2))
