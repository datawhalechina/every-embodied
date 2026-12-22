import json, math
from pathlib import Path
import bpy
from mathutils import Vector
import numpy as np

OUT_DIR = Path("/home/ubuntu/.gemini/antigravity/brain/89109f1c-1b5d-40af-8d81-1e8f6105e5d0/scratch/r3d_compare/flythrough")
IMG_DIR = OUT_DIR / "gt_frames"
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
scene.cycles.samples = 32
scene.render.resolution_x = 640
scene.render.resolution_y = 360
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

cam = scene.camera
orig_loc = cam.location.copy()
orig_fwd = (cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
t_hit = (0.14 - orig_loc.z) / orig_fwd.z if abs(orig_fwd.z) > 1e-4 else 1.8
target = orig_loc + orig_fwd * max(1.0, min(2.4, t_hit))

base_vec = orig_loc - target
base_r = math.hypot(base_vec.x, base_vec.y)
base_az = math.atan2(base_vec.y, base_vec.x)

cam_data = cam.data
w, h = 640, 360
fx = (cam_data.lens / cam_data.sensor_width) * w
fy = fx
cx, cy = w * 0.5, h * 0.5

def look_at(loc, tgt):
    q = (tgt - loc).to_track_quat("-Z", "Y")
    return q.to_euler(), q.to_matrix()

def bl_to_cv(loc, rmat):
    m = rmat.to_4x4()
    m.translation = loc
    return (np.array(m, dtype=float) @ np.diag([1.0, -1.0, -1.0, 1.0])).tolist()

# Smooth closed 90-frame figure-eight / elliptical flythrough around the desk!
# Stays safely inside room walls while showcasing left sunlit window+radiator, low front, right side blocks/succulent, and elevated overview!
N = 90
frames_meta = []
for i in range(N):
    th = 2.0 * math.pi * i / N
    az = base_az + math.radians(44.0 * math.sin(th))
    r = base_r * (0.98 + 0.10 * math.cos(2.0 * th) - 0.06 * math.cos(th))
    z = 0.64 + 0.28 * math.cos(th) + 0.07 * math.sin(2.0 * th)
    # Keep minimum camera height safely above desk plane
    z = max(0.38, min(1.05, z))
    loc = Vector((target.x + r * math.cos(az), target.y + r * math.sin(az), z))
    tgt = target + Vector((0.0, 0.0, 0.02 - 0.03 * math.cos(th)))
    eul, rmat = look_at(loc, tgt)
    cam.location = loc
    cam.rotation_euler = eul
    fname = f"fly_{i:03d}.png"
    scene.render.filepath = str(IMG_DIR / fname)
    bpy.ops.render.render(write_still=True)
    frames_meta.append({
        "index": i,
        "file_name": fname,
        "c2w_opencv": bl_to_cv(loc, rmat),
        "cam_pos_world": [float(loc.x), float(loc.y), float(loc.z)],
        "azimuth_rel_deg": round(44.0 * math.sin(th), 1),
        "height_m": round(float(z), 3),
    })

meta = {"width": w, "height": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "fps": 24, "frames": frames_meta}
(OUT_DIR / "flythrough_poses.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("FLYTHROUGH_GT_DONE:", N, "frames")
