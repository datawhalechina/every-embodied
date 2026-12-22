import json, math, os
from pathlib import Path
import bpy
from mathutils import Vector

OUT_DIR = Path("/home/ubuntu/.gemini/antigravity/brain/89109f1c-1b5d-40af-8d81-1e8f6105e5d0/scratch/r3d_compare/orbit")
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = (d.type == "OPTIX")
scene.cycles.use_denoising = True
scene.cycles.samples = 40
scene.render.resolution_x = 640
scene.render.resolution_y = 360
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

cam = scene.camera
orig_loc = cam.location.copy()
orig_rot = cam.rotation_euler.copy()
orig_fwd = (cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
# Intersect original camera ray with desk plane z = 0.14 (approx prop mid-height)
t_hit = (0.14 - orig_loc.z) / orig_fwd.z if abs(orig_fwd.z) > 1e-4 else 1.8
target = orig_loc + orig_fwd * max(1.0, min(2.4, t_hit))
print("TARGET:", tuple(round(v, 3) for v in target), "ORIG_LOC:", tuple(round(v, 3) for v in orig_loc))

# Keep focal length slightly wider? Keep original 40.18 mm (fov ~48 deg) so full desk stays framed
cam_data = cam.data
lens_mm = cam_data.lens
sensor_w = cam_data.sensor_width
w, h = 640, 360
fx = (lens_mm / sensor_w) * w
fy = fx
cx, cy = w * 0.5, h * 0.5

def look_at(loc, tgt):
    direction = tgt - loc
    rot_quat = direction.to_track_quat("-Z", "Y")
    return rot_quat.to_euler(), rot_quat.to_matrix()

def blender_c2w_to_opencv(loc, rot_mat):
    # Blender cam: +X right, +Y up, -Z forward
    # OpenCV cam:  +X right, +Y down, +Z forward
    c2w_bl = rot_mat.to_4x4()
    c2w_bl.translation = loc
    import numpy as np
    M = np.array(c2w_bl, dtype=float)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return M @ flip

# Check room front/left bounds quickly: original is at (+0.88, -1.80, 0.61) looking toward target (~ +0.05, -0.05, 0.14)
base_vec = orig_loc - target
base_r = math.hypot(base_vec.x, base_vec.y)
base_az = math.atan2(base_vec.y, base_vec.x)  # approx -1.11 rad (-64 deg)

# Smooth 36-frame continuous handheld scan (left-to-right low arc, rise, right-to-left high arc)
poses = []
n_half = 18
for i in range(n_half):
    u = i / (n_half - 1)  # 0..1
    az = base_az + math.radians(-38.0 + 76.0 * u)
    r = base_r * (1.02 - 0.08 * math.sin(math.pi * u))
    z = 0.42 + 0.14 * math.sin(math.pi * u)
    loc = Vector((target.x + r * math.cos(az), target.y + r * math.sin(az), z))
    tgt = target + Vector((0.0, 0.0, 0.02))
    poses.append((f"frame_{i:03d}.png", loc, tgt, "scan"))

for i in range(n_half):
    u = i / (n_half - 1)  # 0..1 (back right -> left, slightly elevated for vertical parallax)
    az = base_az + math.radians(38.0 - 76.0 * u)
    r = base_r * (0.94 - 0.06 * math.sin(math.pi * u))
    z = 0.72 + 0.18 * math.sin(math.pi * u)
    loc = Vector((target.x + r * math.cos(az), target.y + r * math.sin(az), z))
    tgt = target + Vector((0.0, 0.0, -0.01))
    poses.append((f"frame_{n_half + i:03d}.png", loc, tgt, "scan"))

# Held-out canonical hero eval camera (exact original Desk portrait view)
hero_loc = orig_loc.copy()
hero_tgt = target.copy()
hero_dir = (hero_loc + orig_fwd * 1.0)

meta = {
    "width": w,
    "height": h,
    "fx": fx,
    "fy": fy,
    "cx": cx,
    "cy": cy,
    "lens_mm": lens_mm,
    "sensor_width_mm": sensor_w,
    "target_world": [float(target.x), float(target.y), float(target.z)],
    "frames": [],
}

for fname, loc, tgt, split in poses:
    eul, rmat = look_at(loc, tgt)
    cam.location = loc
    cam.rotation_euler = eul
    scene.render.filepath = str(IMG_DIR / fname)
    bpy.ops.render.render(write_still=True)
    c2w_cv = blender_c2w_to_opencv(loc, rmat)
    meta["frames"].append({
        "file_name": fname,
        "split": split,
        "c2w_opencv": c2w_cv.tolist(),
        "cam_pos_world": [float(loc.x), float(loc.y), float(loc.z)],
    })

# Render hero eval frame
cam.location = orig_loc
cam.rotation_euler = orig_rot
hero_rmat = orig_rot.to_matrix()
hero_path = OUT_DIR / "eval_hero.png"
scene.render.filepath = str(hero_path)
bpy.ops.render.render(write_still=True)
meta["eval_hero"] = {
    "file_name": "eval_hero.png",
    "c2w_opencv": blender_c2w_to_opencv(orig_loc, hero_rmat).tolist(),
    "cam_pos_world": [float(orig_loc.x), float(orig_loc.y), float(orig_loc.z)],
}

(OUT_DIR / "transforms_gt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("RENDER_ORBIT_DONE", len(meta["frames"]), "frames + eval_hero.png")
