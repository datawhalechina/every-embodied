"""Standalone real-physics 7-DOF pick-and-place rollout using EE-Arm7 in MuJoCo.

NO kinematic attach, NO weld constraint, NO pose pinning, NO velocity damping hacks!
The 44 mm terracotta cube is lifted, carried, and placed purely by bilateral
silicone-pad Coulomb friction contact (condim=4, mu=1.8).

Outputs:
  - Full physics telemetry JSON (renders/ee_arm7_telemetry.json)
  - 6 crisp 960x540 EGL keyframe renders (renders/pick_1_pre.png .. pick_6_retreat.png)

Usage:
  MUJOCO_GL=egl /data/Data14TB/envs/optpo-mujoco4-py311/bin/python hello_ee_arm7_mujoco.py
"""
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "ee_arm7.xml"
RENDER_DIR = ROOT / "renders"
RENDER_DIR.mkdir(parents=True, exist_ok=True)


def solve_ik_7dof_nullspace(model, data, arm_qpos, arm_dof, q_min, q_max, ee_id,
                            target_pos, target_rot, q_init, q_pref,
                            max_iter=300, damping=0.025, k_null=0.15):
    """Damped least-squares 7-DOF IK with null-space posture regularization."""
    tmp = mujoco.MjData(model)
    tmp.qpos[:] = data.qpos[:]
    q = np.clip(q_init.copy(), q_min, q_max)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for _ in range(max_iter):
        tmp.qpos[arm_qpos] = q
        mujoco.mj_forward(model, tmp)
        pos_err = target_pos - tmp.site_xpos[ee_id]
        cur_rot = tmp.site_xmat[ee_id].reshape(3, 3)
        rot_err = Rotation.from_matrix(target_rot @ cur_rot.T).as_rotvec()
        if np.linalg.norm(pos_err) < 8e-4 and np.linalg.norm(rot_err) < 1.5e-2:
            return q, float(np.linalg.norm(pos_err)), float(np.linalg.norm(rot_err))

        mujoco.mj_jacSite(model, tmp, jacp, jacr, ee_id)
        J = np.vstack([jacp[:, arm_dof], 0.5 * jacr[:, arm_dof]])  # 6 x 7
        err = np.concatenate([pos_err, 0.5 * rot_err])
        JJt = J @ J.T + (damping ** 2) * np.eye(6)
        J_pinv = J.T @ np.linalg.inv(JJt)  # 7 x 6
        N = np.eye(7) - J_pinv @ J         # null-space projector
        dq = J_pinv @ err + k_null * (N @ (q_pref - q))
        q = np.clip(q + np.clip(dq, -0.10, 0.10), q_min, q_max)

    return q, float(np.linalg.norm(pos_err)), float(np.linalg.norm(rot_err))


def quintic(u):
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def measure_pad_forces(model, data, cube_gid, lpad_gid, rpad_gid):
    """Measure exact normal & tangential contact force on each finger pad."""
    res = np.zeros(6)
    f_l_n = f_r_n = f_l_t = f_r_t = 0.0
    n_l = n_r = 0
    for i in range(data.ncon):
        c = data.contact[i]
        pair = {c.geom1, c.geom2}
        if cube_gid not in pair:
            continue
        if lpad_gid in pair:
            mujoco.mj_contactForce(model, data, i, res)
            f_l_n += abs(res[0])
            f_l_t += float(np.linalg.norm(res[1:3]))
            n_l += 1
        elif rpad_gid in pair:
            mujoco.mj_contactForce(model, data, i, res)
            f_r_n += abs(res[0])
            f_r_t += float(np.linalg.norm(res[1:3]))
            n_r += 1
    return f_l_n, f_r_n, f_l_t, f_r_t, n_l, n_r


def run():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    arm_names = [f"j{i}" for i in range(1, 8)]
    arm_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_names]
    arm_qpos = np.array([model.jnt_qposadr[j] for j in arm_jids])
    arm_dof = np.array([model.jnt_dofadr[j] for j in arm_jids])
    q_min = np.array([model.jnt_range[j, 0] for j in arm_jids])
    q_max = np.array([model.jnt_range[j, 1] for j in arm_jids])

    lf_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_finger_joint")
    rf_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_finger_joint")
    lf_qpos, rf_qpos = model.jnt_qposadr[lf_jid], model.jnt_qposadr[rf_jid]
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    cube_qpos = model.jnt_qposadr[cube_jid]
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_cube_geom")
    lpad_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_pad_col")
    rpad_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_pad_col")

    print(f"MuJoCo {mujoco.__version__}  nq={model.nq}  nv={model.nv}  nu={model.nu}")
    assert model.nq == 7 + 2 + 7, f"Expected nq=16, got {model.nq}"
    assert model.nv == 7 + 2 + 6, f"Expected nv=15, got {model.nv}"

    # Initial natural elbow-up posture
    q_home = np.array([-0.42, 0.45, 0.0, 1.50, 0.0, 1.19, 0.42])
    q_pref = np.array([0.0, 0.45, 0.0, 1.45, 0.0, 1.24, 0.0])
    # Gripper opening values (remember inner face y = 0.032 - q_f; cube half-size = 0.022 -> contact at q_f = 0.010!)
    GRIP_OPEN = -0.010   # inner opening = 2*(0.032 - (-0.010)) = 84 mm
    GRIP_CLOSE = 0.0185  # target inner opening = 27 mm -> 7.5 mm preload per side on 44 mm cube!

    data.qpos[arm_qpos] = q_home
    data.qpos[lf_qpos] = GRIP_OPEN
    data.qpos[rf_qpos] = GRIP_OPEN
    data.ctrl[:7] = q_home
    data.ctrl[7] = GRIP_OPEN
    data.ctrl[8] = GRIP_OPEN
    mujoco.mj_forward(model, data)

    # Settle cube briefly on table before grasping
    for _ in range(150):
        mujoco.mj_step(model, data)

    cube_start = data.qpos[cube_qpos : cube_qpos + 3].copy()
    place_xy = np.array([0.36, 0.22])
    R_down = np.diag([1.0, -1.0, -1.0])  # gripper +Z points straight down (-Z world)

    # Solve 7-DOF IK for every waypoint (pad bottom sits 10 mm clear of tabletop at grasp!)
    p_pre = np.array([cube_start[0], cube_start[1], 0.155])
    p_grasp = np.array([cube_start[0], cube_start[1], 0.036])
    p_lift = np.array([cube_start[0], cube_start[1], 0.190])
    p_place_pre = np.array([place_xy[0], place_xy[1], 0.190])
    p_place = np.array([place_xy[0], place_xy[1], 0.036])
    p_retreat = np.array([place_xy[0], place_xy[1], 0.190])

    q_pre, pe, re = solve_ik_7dof_nullspace(model, data, arm_qpos, arm_dof, q_min, q_max, ee_id, p_pre, R_down, q_home, q_pref)
    print(f"IK pre:        pos_err={pe*1000:.2f}mm rot_err={math.degrees(re):.2f}deg")
    q_grasp, pe, re = solve_ik_7dof_nullspace(model, data, arm_qpos, arm_dof, q_min, q_max, ee_id, p_grasp, R_down, q_pre, q_pref)
    print(f"IK grasp:      pos_err={pe*1000:.2f}mm rot_err={math.degrees(re):.2f}deg")
    q_lift, pe, re = solve_ik_7dof_nullspace(model, data, arm_qpos, arm_dof, q_min, q_max, ee_id, p_lift, R_down, q_grasp, q_pref)
    print(f"IK lift:       pos_err={pe*1000:.2f}mm rot_err={math.degrees(re):.2f}deg")
    q_place_pre, pe, re = solve_ik_7dof_nullspace(model, data, arm_qpos, arm_dof, q_min, q_max, ee_id, p_place_pre, R_down, q_lift, q_pref)
    print(f"IK place_pre:  pos_err={pe*1000:.2f}mm rot_err={math.degrees(re):.2f}deg")
    q_place, pe, re = solve_ik_7dof_nullspace(model, data, arm_qpos, arm_dof, q_min, q_max, ee_id, p_place, R_down, q_place_pre, q_pref)
    print(f"IK place:      pos_err={pe*1000:.2f}mm rot_err={math.degrees(re):.2f}deg")
    q_retreat, pe, re = solve_ik_7dof_nullspace(model, data, arm_qpos, arm_dof, q_min, q_max, ee_id, p_retreat, R_down, q_place, q_pref)
    print(f"IK retreat:    pos_err={pe*1000:.2f}mm rot_err={math.degrees(re):.2f}deg")

    # Setup EGL offscreen renderer
    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.22, 0.02, 0.21]
    cam.distance = 1.02
    cam.azimuth = 136.0
    cam.elevation = -23.0

    telemetry = {
        "mujoco_version": mujoco.__version__,
        "nq": int(model.nq),
        "nv": int(model.nv),
        "cube_start": cube_start.tolist(),
        "place_xy": place_xy.tolist(),
        "kinematic_attach": False,
        "frames": {},
        "max_normal_force_left_N": 0.0,
        "max_normal_force_right_N": 0.0,
        "max_cube_z_m": float(cube_start[2]),
        "min_lift_normal_N": 999.0,
    }
    carry_trace = []

    def snap(name):
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()
        p = RENDER_DIR / f"{name}.png"
        Image.fromarray(rgb).save(p)
        fln, frn, flt, frt, nl, nr = measure_pad_forces(model, data, cube_gid, lpad_gid, rpad_gid)
        cz = data.qpos[cube_qpos : cube_qpos + 3].tolist()
        telemetry["frames"][name] = {
            "cube_pos": [round(x, 4) for x in cz],
            "normal_L_N": round(fln, 3),
            "normal_R_N": round(frn, 3),
            "tangent_L_N": round(flt, 3),
            "tangent_R_N": round(frt, 3),
            "contacts_LR": [nl, nr],
        }
        print(f"SNAP {name:18s} cube={[round(x,3) for x in cz]} N_L={fln:.2f}N N_R={frn:.2f}N c={nl}/{nr}")

    def move_to(q_tgt, grip_tgt, duration_s, record_carry=False):
        q0 = data.ctrl[:7].copy()
        g0 = float(data.ctrl[7])
        steps = max(1, int(round(duration_s / model.opt.timestep)))
        for s in range(1, steps + 1):
            u = quintic(s / steps)
            data.ctrl[:7] = q0 + u * (q_tgt - q0)
            data.ctrl[7] = g0 + u * (grip_tgt - g0)
            data.ctrl[8] = g0 + u * (grip_tgt - g0)
            mujoco.mj_step(model, data)
            if s % 10 == 0:
                fln, frn, flt, frt, nl, nr = measure_pad_forces(model, data, cube_gid, lpad_gid, rpad_gid)
                cz = float(data.qpos[cube_qpos + 2])
                telemetry["max_normal_force_left_N"] = max(telemetry["max_normal_force_left_N"], fln)
                telemetry["max_normal_force_right_N"] = max(telemetry["max_normal_force_right_N"], frn)
                telemetry["max_cube_z_m"] = max(telemetry["max_cube_z_m"], cz)
                if record_carry:
                    telemetry["min_lift_normal_N"] = min(telemetry["min_lift_normal_N"], min(fln, frn))
                    carry_trace.append((round(data.time, 3), round(cz, 4), round(fln, 3), round(frn, 3)))

    # 1. Pre-grasp approach
    move_to(q_pre, GRIP_OPEN, 0.9)
    snap("pick_1_pre")

    # 2. Descend to grasp height (wait briefly so gravity sag settles)
    move_to(q_grasp, GRIP_OPEN, 0.75)
    move_to(q_grasp, GRIP_OPEN, 0.15)
    snap("pick_2_grasp")

    # 3. Close gripper -> real bilateral silicone friction clamping!
    move_to(q_grasp, GRIP_CLOSE, 0.55)
    move_to(q_grasp, GRIP_CLOSE, 0.25)
    snap("pick_3_close")

    # 4. Lift vertically & transport purely by Coulomb friction!
    move_to(q_lift, GRIP_CLOSE, 0.90, record_carry=True)
    move_to(0.5 * (q_lift + q_place_pre), GRIP_CLOSE, 0.65, record_carry=True)
    snap("pick_4_transit")
    move_to(q_place_pre, GRIP_CLOSE, 0.65, record_carry=True)

    # 5. Lower onto teal target zone and open fingers naturally (no pose pinning!)
    move_to(q_place, GRIP_CLOSE, 0.90, record_carry=True)
    move_to(q_place, GRIP_OPEN, 0.45)
    move_to(q_place, GRIP_OPEN, 0.25)
    snap("pick_5_settle")

    # 6. Retreat vertically upward cleanly
    move_to(q_retreat, GRIP_OPEN, 0.75)
    snap("pick_6_retreat")

    cube_end = data.qpos[cube_qpos : cube_qpos + 3].copy()
    xy_err = float(np.linalg.norm(cube_end[:2] - place_xy))
    telemetry["cube_end"] = [round(float(x), 4) for x in cube_end]
    telemetry["place_xy_error_mm"] = round(xy_err * 1000.0, 2)
    telemetry["success"] = bool(
        telemetry["max_cube_z_m"] > 0.14
        and telemetry["min_lift_normal_N"] > 0.5
        and xy_err < 0.035
        and abs(cube_end[2] - 0.022) < 0.004
    )
    telemetry["carry_samples"] = len(carry_trace)
    (RENDER_DIR / "ee_arm7_telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print("\n=== PHYSICS VERIFICATION ===")
    print(f"  kinematic_attach:     {telemetry['kinematic_attach']}")
    print(f"  max_cube_z:           {telemetry['max_cube_z_m']*1000:.1f} mm  (start {cube_start[2]*1000:.1f} mm)")
    print(f"  max_normal_force L/R: {telemetry['max_normal_force_left_N']:.2f} / {telemetry['max_normal_force_right_N']:.2f} N")
    print(f"  min_lift_normal:      {telemetry['min_lift_normal_N']:.2f} N")
    print(f"  final_cube_pos:       {[round(x, 4) for x in cube_end]}  (xy_err={xy_err*1000:.1f} mm)")
    print(f"  SUCCESS:              {telemetry['success']}")
    renderer.close()


if __name__ == "__main__":
    run()
