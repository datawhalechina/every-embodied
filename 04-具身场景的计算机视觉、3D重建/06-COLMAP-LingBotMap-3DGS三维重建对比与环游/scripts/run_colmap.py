import json, time
from pathlib import Path
import numpy as np
import pycolmap

WORK = Path("/home/ubuntu/.gemini/antigravity/brain/89109f1c-1b5d-40af-8d81-1e8f6105e5d0/scratch/r3d_compare")
IMG_DIR = WORK / "orbit/images"
OUT_DIR = WORK / "colmap_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = OUT_DIR / "database.db"
SPARSE_DIR = OUT_DIR / "sparse"
SPARSE_DIR.mkdir(parents=True, exist_ok=True)

if DB_PATH.exists():
    DB_PATH.unlink()

t0 = time.perf_counter()
# Use shared single pinhole camera for accurate intrinsic prior
meta = json.loads((WORK / "orbit/transforms_gt.json").read_text(encoding="utf-8"))
w, h = meta["width"], meta["height"]
fx, fy, cx, cy = meta["fx"], meta["fy"], meta["cx"], meta["cy"]

reader_opts = pycolmap.ImageReaderOptions()
reader_opts.camera_model = "PINHOLE"
reader_opts.camera_params = f"{fx},{fy},{cx},{cy}"

ext_opts = pycolmap.FeatureExtractionOptions()
ext_opts.sift.max_num_features = 8192

pycolmap.extract_features(
    database_path=str(DB_PATH),
    image_path=str(IMG_DIR),
    camera_mode=pycolmap.CameraMode.SINGLE,
    reader_options=reader_opts,
    extraction_options=ext_opts,
)
t1 = time.perf_counter()
pycolmap.match_exhaustive(database_path=str(DB_PATH))
t2 = time.perf_counter()
maps = pycolmap.incremental_mapping(
    database_path=str(DB_PATH),
    image_path=str(IMG_DIR),
    output_path=str(SPARSE_DIR),
)
t3 = time.perf_counter()

if not maps:
    raise RuntimeError("COLMAP incremental_mapping produced no models!")

best_id = max(maps, key=lambda k: len(maps[k].images))
rec = maps[best_id]

pts = []
cols = []
errs = []
for pid, p3d in rec.points3D.items():
    pts.append(p3d.xyz)
    cols.append(p3d.color)
    errs.append(p3d.error)
pts = np.array(pts, dtype=np.float32)
cols = np.array(cols, dtype=np.uint8)
errs = np.array(errs, dtype=np.float32)

cam_poses = {}
for img_id, img in rec.images.items():
    cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    R = cfw.rotation.matrix()
    t = cfw.translation
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    c2w = np.linalg.inv(w2c)
    cam_poses[img.name] = {
        "w2c": w2c.tolist(),
        "c2w": c2w.tolist(),
        "cam_pos": c2w[:3, 3].tolist(),
    }

# Save estimated camera intrinsics
cam0 = next(iter(rec.cameras.values()))
stats = {
    "pycolmap_version": pycolmap.__version__,
    "num_images_total": len(meta["frames"]),
    "num_images_registered": len(rec.images),
    "num_points3d": int(len(pts)),
    "mean_reproj_error_px": float(errs.mean()) if len(errs) else 0.0,
    "median_reproj_error_px": float(np.median(errs)) if len(errs) else 0.0,
    "time_extract_s": round(t1 - t0, 2),
    "time_match_s": round(t2 - t1, 2),
    "time_mapping_s": round(t3 - t2, 2),
    "time_total_s": round(t3 - t0, 2),
    "camera_model": str(cam0.model),
    "camera_params": [float(v) for v in cam0.params],
}

np.savez(OUT_DIR / "colmap_points.npz", xyz=pts, rgb=cols, err=errs)
(OUT_DIR / "colmap_poses.json").write_text(json.dumps(cam_poses, indent=2), encoding="utf-8")
(OUT_DIR / "colmap_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("COLMAP_DONE:", json.dumps(stats, indent=2))
