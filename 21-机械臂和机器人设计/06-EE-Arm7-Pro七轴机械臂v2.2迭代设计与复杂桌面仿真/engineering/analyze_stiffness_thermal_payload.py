#!/usr/bin/env python3
"""Quantitative engineering audit for EE-Arm7 Pro (v2.4 / 860 mm flange).

Strictly read-only on parent XML/JSON/mesh files. Outputs:
  - engineering/stiffness_thermal_payload.json
  - engineering/payload_reach_thermal_curve.png

Usage:
  /data/Data14TB/envs/optpo-mujoco4-py311/bin/python engineering/analyze_stiffness_thermal_payload.py --compute
  /data/Data14TB/envs/adept-ava-cu128-py311/bin/python engineering/analyze_stiffness_thermal_payload.py --plot
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Any

import numpy as np

ENG_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = ENG_DIR.parent
XML_PATH = ROOT_DIR / "ee_arm7_pro.xml"
INERTIA_PATH = ROOT_DIR / "ee_arm7_pro_inertia.json"
MESH_DIR = ROOT_DIR / "meshes"
OUT_JSON = ENG_DIR / "stiffness_thermal_payload.json"
OUT_PNG = ENG_DIR / "payload_reach_thermal_curve.png"

# Locked EE-Arm7 Pro (v2.4) joint torque ratings [N*m]
JOINT_NAMES = ["J1", "J2", "J3", "J4", "J5", "J6", "J7"]
MUJOCO_JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6", "j7"]
TAU_CONT = np.array([52.0, 78.0, 38.0, 40.0, 14.0, 14.0, 6.0])
TAU_PEAK = np.array([110.0, 160.0, 82.0, 85.0, 30.0, 30.0, 16.0])
SHF25_RATED = 67.0  # Harmonic Drive SHF-25-100-2UH L10 rated torque [N*m]
SHF25_REPEATED_PEAK = 157.0
SHF20_RATED = 40.0  # Harmonic Drive SHF-20-100-2UH L10 rated torque [N*m]
SHF20_REPEATED_PEAK = 82.0
SHF17_RATED = 24.0  # Harmonic Drive SHF-17-100-2UH L10 rated torque [N*m]
SHF14_RATED = 7.8   # Harmonic Drive SHF-14-100-2UH L10 rated torque [N*m]

# Exact kinematics from ee_arm7_pro.xml
D0 = 0.088
D1 = 0.162
D3 = 0.390
D5 = 0.370
D7 = 0.100  # J6 -> link7_flange (0.065) + gripper_base mount (0.035)
TCP_OFFSET = 0.115  # ee_site z inside gripper_base
Z_J2 = D0 + D1  # 0.250 m
FLANGE_MAX = D3 + D5 + D7  # 0.860 m
TCP_MAX = FLANGE_MAX + TCP_OFFSET  # 0.975 m
G = 9.81

# Joint limits from ee_arm7_pro.xml [rad]
Q_LIMITS = {
    "j2": (-2.1817, 2.1817),  # +-125 deg
    "j4": (-2.4435, 2.4435),  # +-140 deg
    "j6": (-2.2689, 2.2689),  # +-130 deg
}

ARM_BODIES = [
    "link0_base",
    "link1_shoulder",
    "link2_arm_root",
    "link3_upper_arm",
    "link4_elbow",
    "link5_forearm",
    "link6_wrist",
    "link7_flange",
    "gripper_base",
    "left_finger",
    "right_finger",
]


def solve_planar_ik_for_flange_reach(
    r_flange: float, l1: float = D3, l2: float = D5, d7: float = D7, q4_max: float = 2.4435
) -> tuple[float, float, float, bool]:
    """Return (q2, q4, q6, is_level_horizontal) for target horizontal flange radius r_flange.

    Convention (ee_arm7_pro.xml):
      - All pitch axes (j2, j4, j6) are +Y.
      - Zero angles point straight up (+Z).
      - Positive rotation tilts +Z toward +X (sin(theta), 0, cos(theta)).
    For r_flange >= 0.3606 m, the wrist (J6) is at (r_flange - d7, 0) relative to J2 and
    the flange/TCP extend perfectly horizontally along +X (q2 + q4 + q6 = pi/2).
    For 0.20 m <= r_flange < 0.3606 m, J4 would exceed +140 deg if held level, so we clamp
    J4 = +140 deg (elbow-up) and tuck J6 downward/inward so x_flange == r_flange while staying
    strictly inside joint limits.
    """
    r_w = r_flange - d7
    r_w_min_lim = math.sqrt(l1**2 + l2**2 + 2.0 * l1 * l2 * math.cos(q4_max))

    if r_w >= r_w_min_lim - 1e-12:
        cos_q4 = np.clip((r_w**2 - l1**2 - l2**2) / (2.0 * l1 * l2), -1.0, 1.0)
        q4 = math.acos(cos_q4)  # elbow-up (q4 >= 0)
        # Angle from +X to wrist vector is 0; angle from +Z is pi/2
        beta = math.atan2(l2 * math.sin(q4), l1 + l2 * math.cos(q4))
        q2 = 0.5 * math.pi - beta
        q6 = 0.5 * math.pi - (q2 + q4)
        return q2, q4, q6, True

    # Joint-limit-respecting tucked posture keeping J6 at z=z_J2 (horizontal shoulder-to-wrist)
    # and pitching J6 downward/inward to achieve x_flange = r_flange.
    q4 = q4_max
    beta = math.atan2(l2 * math.sin(q4), l1 + l2 * math.cos(q4))
    q2 = 0.5 * math.pi - beta
    dx = np.clip(r_flange - r_w_min_lim, -d7, d7)
    # Flange direction (sin(phi), 0, cos(phi)) with cos(phi) <= 0 (pointing down/back)
    phi = math.acos(-math.sqrt(max(0.0, 1.0 - (dx / d7) ** 2)))
    if dx < 0:
        phi = 2.0 * math.pi - phi  # negative sin(phi) -> tucked inward toward -X
    # Normalize phi relative to (q2 + q4) so q6 is within [-pi, pi]
    q6 = phi - (q2 + q4)
    while q6 > math.pi:
        q6 -= 2.0 * math.pi
    while q6 < -math.pi:
        q6 += 2.0 * math.pi
    # Check joint limit; if downward tuck exceeds q6 limit, tuck upward (negative cos)
    if not (Q_LIMITS["j6"][0] <= q6 <= Q_LIMITS["j6"][1]):
        phi_up = math.asin(dx / d7)  # cos > 0, pointing upward/inward
        q6 = phi_up - (q2 + q4)
        while q6 > math.pi:
            q6 -= 2.0 * math.pi
        while q6 < -math.pi:
            q6 += 2.0 * math.pi
    return q2, q4, q6, False


def _make_payload_xml(mass_kg: float) -> str:
    """Return XML string with a rigid point-like payload attached at ee_site (TCP)."""
    raw = XML_PATH.read_text(encoding="utf-8")
    if mass_kg <= 0.0:
        return raw
    # Compact cube inertia (side = 0.04 m) attached rigidly at gripper_base (0, 0, 0.115)
    inertia = mass_kg * (0.04**2) / 6.0
    marker = '<site name="ee_site" pos="0 0 0.115"'
    assert marker in raw, "ee_site marker not found in ee_arm7_pro.xml"
    inject = (
        f'<body name="eval_payload" pos="0 0 0.115" gravcomp="0">\n'
        f'                        <inertial pos="0 0 0" mass="{mass_kg:.6f}" '
        f'diaginertia="{inertia:.8e} {inertia:.8e} {inertia:.8e}"/>\n'
        f'                      </body>\n                      '
        + marker
    )
    return raw.replace(marker, inject, 1)


def _read_mesh_section_dims(obj_name: str) -> dict[str, float]:
    pts = []
    for line in (MESH_DIR / obj_name).read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            pts.append([float(x) for x in line.split()[1:4]])
    arr = np.asarray(pts)
    zm = 0.5 * (arr[:, 2].min() + arr[:, 2].max())
    sl = arr[np.abs(arr[:, 2] - zm) < 0.02]
    if len(sl) == 0:
        # Extruded tube with rings near ends / tapered ends: take max outer envelope
        sl = arr
    od_x = float(sl[:, 0].max() - sl[:, 0].min())
    od_y = float(sl[:, 1].max() - sl[:, 1].min())
    z_min = float(arr[:, 2].min())
    z_max = float(arr[:, 2].max())
    return {
        "od_x_m": od_x,
        "od_y_m": od_y,
        "z_min_m": z_min,
        "z_max_m": z_max,
        "tube_length_m": z_max - z_min,
    }


def _ellipse_I(od_x: float, od_y: float, t: float) -> tuple[float, float, float]:
    """Hollow elliptical cross-section second moments of area and area.

    Returns (I_yy, I_xx, area):
      - I_yy: bending about local Y (pitch axis, extreme fiber at +-x = +-od_x/2)
      - I_xx: bending about local X (extreme fiber at +-y = +-od_y/2)
    """
    ax = 0.5 * od_x
    ay = 0.5 * od_y
    ax_in = max(0.0, ax - t)
    ay_in = max(0.0, ay - t)
    I_yy = (math.pi / 4.0) * (ay * ax**3 - ay_in * ax_in**3)
    I_xx = (math.pi / 4.0) * (ax * ay**3 - ax_in * ay_in**3)
    area = math.pi * (ax * ay - ax_in * ay_in)
    return I_yy, I_xx, area


def compute_mujoco_sweep() -> dict[str, Any]:
    import mujoco

    def load_model(mass_kg: float, zero_armature: bool = False):
        xml_str = _make_payload_xml(mass_kg)
        # Resolve relative mesh paths cleanly by changing assets or loading from root dir
        xml_str = xml_str.replace('file="meshes/', f'file="{MESH_DIR.as_posix()}/')
        m = mujoco.MjModel.from_xml_string(xml_str)
        if zero_armature:
            m.dof_armature[:] = 0.0
        d = mujoco.MjData(m)
        return m, d

    m0, d0 = load_model(0.0)
    j_dofs = [int(m0.jnt_dofadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in MUJOCO_JOINTS]
    j_qpos = [int(m0.jnt_qposadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in MUJOCO_JOINTS]
    ee_site_id = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    grip_body_id = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "gripper_base")
    j_body_ids = [int(m0.jnt_bodyid[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in MUJOCO_JOINTS]

    # Audit model facts directly from MjModel
    body_masses = {}
    gravcomps = {}
    for bn in ARM_BODIES:
        bid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, bn)
        body_masses[bn] = float(m0.body_mass[bid])
        gravcomps[bn] = float(m0.body_gravcomp[bid])
    total_mass = float(sum(body_masses.values()))
    armatures = [float(m0.dof_armature[idx]) for idx in j_dofs]

    payloads = [0.0, 1.0, 2.0, 3.0, 4.0]
    r_flanges = np.round(np.arange(0.20, 0.8601, 0.02), 4).tolist()
    r_w_min_lim = math.sqrt(D3**2 + D5**2 + 2.0 * D3 * D5 * math.cos(Q_LIMITS["j4"][1]))
    r_flange_level_min = r_w_min_lim + D7

    # Pre-load models for each payload (with & without armature)
    models_arm = {mp: load_model(mp, zero_armature=False) for mp in payloads}
    models_noarm = {mp: load_model(mp, zero_armature=True) for mp in payloads}

    def eval_pose(m, d, q2, q4, q6, qacc_arm=None):
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qacc[:] = 0.0
        d.qpos[j_qpos[1]] = q2
        d.qpos[j_qpos[3]] = q4
        d.qpos[j_qpos[5]] = q6
        if qacc_arm is not None:
            for k, idx in enumerate(j_dofs):
                d.qacc[idx] = qacc_arm[k]
            mujoco.mj_inverse(m, d)
            tau = np.array([float(d.qfrc_inverse[idx]) for idx in j_dofs])
        else:
            mujoco.mj_forward(m, d)
            tau = np.array([float(d.qfrc_bias[idx]) for idx in j_dofs])
        return tau

    sweep_rows = []
    max_jac_check_err = 0.0

    # Store per-payload arrays for plotting/summary
    static_by_payload = {str(int(mp)): [] for mp in payloads}
    dyn2_by_payload = {str(int(mp)): [] for mp in payloads}
    dyn5_by_payload = {str(int(mp)): [] for mp in payloads}
    dyn5_noarm_by_payload = {str(int(mp)): [] for mp in payloads}

    # Exact payload-limit curves [kg] vs reach
    lim_cont_lock = []
    lim_shf25_l10 = []
    lim_dyn2_peak = []
    lim_dyn5_peak = []
    lim_dyn5_noarm_peak = []
    limiting_joint_cont = []
    limiting_joint_dyn5 = []

    for rf in r_flanges:
        q2, q4, q6, is_level = solve_planar_ik_for_flange_reach(rf)
        # Forward kinematics check on 0 kg model
        m_ref, d_ref = models_arm[0.0]
        d_ref.qpos[:] = 0.0
        d_ref.qvel[:] = 0.0
        d_ref.qpos[j_qpos[1]] = q2
        d_ref.qpos[j_qpos[3]] = q4
        d_ref.qpos[j_qpos[5]] = q6
        mujoco.mj_forward(m_ref, d_ref)
        flange_pos = d_ref.xpos[grip_body_id].copy()
        tcp_pos = d_ref.site_xpos[ee_site_id].copy()
        j_pos_x = [float(d_ref.xpos[bid][0]) for bid in j_body_ids]
        j_pos_z = [float(d_ref.xpos[bid][2]) for bid in j_body_ids]
        # Verify Jacobian cross-check for static payload increment
        jacp = np.zeros((3, m_ref.nv))
        mujoco.mj_jacSite(m_ref, d_ref, jacp, None, ee_site_id)
        jac_z = np.array([float(jacp[2, idx]) for idx in j_dofs])

        # Lever arms from each joint to TCP (horizontal and 3D radial in x-z plane)
        rx_j_to_tcp = [max(0.05, float(tcp_pos[0] - j_pos_x[k])) for k in range(7)]
        r_j_to_tcp_xz = [
            max(0.05, float(math.hypot(tcp_pos[0] - j_pos_x[k], tcp_pos[2] - j_pos_z[k]))) for k in range(7)
        ]

        def compute_joint_dyn_worst_case(m, d, a_tip: float) -> np.ndarray:
            """Compute worst-case E-stop / accel torque magnitude for each joint j=1..7.

            Pitch joints (J2, J4, J6): upward deceleration (+a_tip along +Z) decelerating a
            downward tip motion so inertial load ADDS to gravity.
              - Single-joint rigid-boom E-stop about joint j: |qdd_j| = a_tip / r_j_to_tcp_xz.
              - Sign chosen so inertial torque adds to static gravity torque at joint j.
            Yaw joint (J1): horizontal tangential E-stop (+a_tip along Y) about J1.
            Roll joints (J3, J5, J7): straight-pose lever arm is 0 along axis, so we evaluate
            both exact straight-pose inverse dynamics (0.0) and report eccentric-COM worst-case
            separately in full_extension_table.
            """
            tau_static = eval_pose(m, d, q2, q4, q6, qacc_arm=None)
            tau_wc = np.abs(tau_static).copy()
            # J1 horizontal tangential braking
            qdd_j1 = a_tip / max(0.05, float(abs(tcp_pos[0])))
            qacc = np.zeros(7)
            qacc[0] = qdd_j1
            tau_j1 = eval_pose(m, d, q2, q4, q6, qacc_arm=qacc)
            tau_wc[0] = max(tau_wc[0], abs(tau_j1[0]))
            # Pitch joints J2, J4, J6: test both signs of single-joint E-stop acceleration
            # to guarantee exact worst-case additive to gravity even for tucked poses
            for k in (1, 3, 5):
                qdd_mag = a_tip / r_j_to_tcp_xz[k]
                best = abs(tau_static[k])
                for sgn in (-1.0, 1.0):
                    qacc = np.zeros(7)
                    qacc[k] = sgn * qdd_mag
                    t_try = eval_pose(m, d, q2, q4, q6, qacc_arm=qacc)
                    best = max(best, abs(t_try[k]))
                tau_wc[k] = best
            return tau_wc

        # Collect for all payloads
        t_stat_map = {}
        t_dyn2_map = {}
        t_dyn5_map = {}
        t_dyn5_na_map = {}
        for mp in payloads:
            mp_key = str(int(mp))
            ts = eval_pose(*models_arm[mp], q2, q4, q6, qacc_arm=None)
            if mp > 0:
                ts0 = t_stat_map["0"]
                pred = ts0 + mp * G * jac_z
                err = float(np.max(np.abs(ts - pred)))
                max_jac_check_err = max(max_jac_check_err, err)
            td2 = compute_joint_dyn_worst_case(*models_arm[mp], 2.0)
            td5 = compute_joint_dyn_worst_case(*models_arm[mp], 5.0)
            td5_na = compute_joint_dyn_worst_case(*models_noarm[mp], 5.0)
            t_stat_map[mp_key] = ts
            t_dyn2_map[mp_key] = td2
            t_dyn5_map[mp_key] = td5
            t_dyn5_na_map[mp_key] = td5_na
            static_by_payload[mp_key].append([round(float(x), 4) for x in ts])
            dyn2_by_payload[mp_key].append([round(float(x), 4) for x in td2])
            dyn5_by_payload[mp_key].append([round(float(x), 4) for x in td5])
            dyn5_noarm_by_payload[mp_key].append([round(float(x), 4) for x in td5_na])

        # Exact linear root for max allowable payload m_max [kg] at this reach
        def max_payload_for_limits(t0: np.ndarray, t1: np.ndarray, limits: np.ndarray) -> tuple[float, str]:
            best_m = 1e9
            lim_j = "none"
            for k in range(7):
                a = abs(float(t0[k]))
                s = abs(float(t1[k])) - a
                if s <= 1e-6:
                    continue
                m_k = (float(limits[k]) - a) / s
                if m_k < best_m:
                    best_m = m_k
                    lim_j = JOINT_NAMES[k]
            return max(0.0, float(best_m)), lim_j

        shf25_limits = TAU_CONT.copy()
        shf25_limits[1] = SHF25_RATED  # 67 N*m L10 continuous rated limit for J2

        mc, ljc = max_payload_for_limits(np.abs(t_stat_map["0"]), np.abs(t_stat_map["1"]), TAU_CONT)
        mshf, _ = max_payload_for_limits(np.abs(t_stat_map["0"]), np.abs(t_stat_map["1"]), shf25_limits)
        md2, _ = max_payload_for_limits(t_dyn2_map["0"], t_dyn2_map["1"], TAU_PEAK)
        md5, ljd5 = max_payload_for_limits(t_dyn5_map["0"], t_dyn5_map["1"], TAU_PEAK)
        md5_na, _ = max_payload_for_limits(t_dyn5_na_map["0"], t_dyn5_na_map["1"], TAU_PEAK)

        lim_cont_lock.append(round(mc, 4))
        lim_shf25_l10.append(round(mshf, 4))
        lim_dyn2_peak.append(round(md2, 4))
        lim_dyn5_peak.append(round(md5, 4))
        lim_dyn5_noarm_peak.append(round(md5_na, 4))
        limiting_joint_cont.append(ljc)
        limiting_joint_dyn5.append(ljd5)

        sweep_rows.append(
            {
                "r_flange_m": rf,
                "r_tcp_m": round(float(tcp_pos[0]), 4),
                "z_flange_m": round(float(flange_pos[2]), 4),
                "z_tcp_m": round(float(tcp_pos[2]), 4),
                "q2_deg": round(math.degrees(q2), 3),
                "q4_deg": round(math.degrees(q4), 3),
                "q6_deg": round(math.degrees(q6), 3),
                "is_level_horizontal": bool(is_level),
            }
        )

    # Full horizontal extension (r_flange = 0.860 m, r_tcp = 0.975 m) detailed 7-joint audit
    q2_f, q4_f, q6_f = 0.5 * math.pi, 0.0, 0.0
    m_2, d_2 = models_arm[2.0]
    m_3, d_3 = models_arm[3.0]
    m_0, d_0 = models_arm[0.0]

    # Also compute Cartesian vertical E-stop (dls / min-norm qacc) at full extension for comparison
    def cartesian_vertical_estop(m, d, a_tip: float) -> tuple[np.ndarray, np.ndarray]:
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qpos[j_qpos[1]] = q2_f
        mujoco.mj_forward(m, d)
        jacp = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jacp, None, ee_site_id)
        jz = np.array([[float(jacp[2, idx]) for idx in j_dofs]])
        qacc_arm = (np.linalg.pinv(jz) @ np.array([a_tip])).ravel()
        tau = eval_pose(m, d, q2_f, q4_f, q6_f, qacc_arm=qacc_arm)
        return qacc_arm, tau

    qacc_c5_2, tau_c5_2 = cartesian_vertical_estop(m_2, d_2, 5.0)
    qacc_c5_3, tau_c5_3 = cartesian_vertical_estop(m_3, d_3, 5.0)

    # Rotor armature share at J2 for a_tip = 5 m/s^2 single-joint E-stop
    qdd_j2_5 = 5.0 / TCP_MAX
    j2_armature_torque_5 = armatures[1] * qdd_j2_5
    j2_armature_torque_2 = armatures[1] * (2.0 / TCP_MAX)

    # Eccentric payload torque sensitivity on J3/J5/J7 (e.g., 50 mm radial offset)
    ecc_m = 0.05
    ecc_note = {
        "offset_m": ecc_m,
        "2kg_static_Nm": round(2.0 * G * ecc_m, 3),
        "3kg_static_Nm": round(3.0 * G * ecc_m, 3),
        "2kg_5mps2_Nm": round(2.0 * (G + 5.0) * ecc_m, 3),
        "3kg_5mps2_Nm": round(3.0 * (G + 5.0) * ecc_m, 3),
    }

    # Check exact J2 static torque decomposition at full extension
    full_idx = -1
    j2_static_full = {mp: float(static_by_payload[mp][full_idx][1]) for mp in ["0", "1", "2", "3", "4"]}
    j4_static_full = {mp: float(static_by_payload[mp][full_idx][3]) for mp in ["0", "1", "2", "3", "4"]}
    j6_static_full = {mp: float(static_by_payload[mp][full_idx][5]) for mp in ["0", "1", "2", "3", "4"]}

    # Maximum reach where 2 kg and 3 kg are allowed under each criterion
    def max_reach_for_payload(target_mp: float, curve: list[float]) -> float | None:
        valid = [r_flanges[i] for i, v in enumerate(curve) if v >= target_mp - 1e-6]
        return max(valid) if valid else None

    return {
        "source": "MuJoCo 4.0.1 rigid-body inverse dynamics on ../ee_arm7_pro.xml (gravcomp=0)",
        "model_facts": {
            "d0_m": D0,
            "d1_m": D1,
            "d3_m": D3,
            "d5_m": D5,
            "d7_m": D7,
            "tcp_offset_m": TCP_OFFSET,
            "z_j2_m": Z_J2,
            "j2_to_flange_m": FLANGE_MAX,
            "j2_to_tcp_m": TCP_MAX,
            "r_flange_level_min_j4_limit_m": round(r_flange_level_min, 4),
            "total_mass_kg": round(total_mass, 4),
            "bare_arm_no_gripper_kg": round(total_mass - (0.54 + 0.06 + 0.06), 4),
            "moving_mass_above_j1_kg": round(total_mass - body_masses["link0_base"], 4),
            "body_masses_kg": {k: round(v, 4) for k, v in body_masses.items()},
            "gravcomp_all_zero": all(abs(v) < 1e-12 for v in gravcomps.values()),
            "armatures_kgm2": armatures,
            "tau_cont_Nm": TAU_CONT.tolist(),
            "tau_peak_Nm": TAU_PEAK.tolist(),
            "shf_catalog_ref_Nm": {
                "SHF-25-100-2UH_rated_L10": SHF25_RATED,
                "SHF-25-100-2UH_repeated_peak": SHF25_REPEATED_PEAK,
                "SHF-20-100-2UH_rated_L10": SHF20_RATED,
                "SHF-20-100-2UH_repeated_peak": SHF20_REPEATED_PEAK,
                "SHF-17-100-2UH_rated_L10": SHF17_RATED,
                "SHF-14-100-2UH_rated_L10": SHF14_RATED,
            },
            "jacobian_static_crosscheck_max_err_Nm": max_jac_check_err,
        },
        "r_flanges_m": r_flanges,
        "r_tcps_m": [row["r_tcp_m"] for row in sweep_rows],
        "sweep_poses": sweep_rows,
        "static_torques_Nm": static_by_payload,
        "dyn_2mps2_peak_torques_Nm": dyn2_by_payload,
        "dyn_5mps2_peak_torques_Nm": dyn5_by_payload,
        "dyn_5mps2_noarm_torques_Nm": dyn5_noarm_by_payload,
        "payload_limit_curves_kg": {
            "cont_locked_ratings": lim_cont_lock,
            "cont_with_shf25_67Nm_cap": lim_shf25_l10,
            "peak_dyn_2mps2_with_armature": lim_dyn2_peak,
            "peak_dyn_5mps2_with_armature": lim_dyn5_peak,
            "peak_dyn_5mps2_no_armature": lim_dyn5_noarm_peak,
            "limiting_joint_cont": limiting_joint_cont,
            "limiting_joint_dyn5": limiting_joint_dyn5,
        },
        "max_flange_reach_for_payload_m": {
            "2kg_cont_locked": max_reach_for_payload(2.0, lim_cont_lock),
            "2kg_shf25_67Nm": max_reach_for_payload(2.0, lim_shf25_l10),
            "2kg_dyn2_peak": max_reach_for_payload(2.0, lim_dyn2_peak),
            "2kg_dyn5_peak": max_reach_for_payload(2.0, lim_dyn5_peak),
            "3kg_cont_locked": max_reach_for_payload(3.0, lim_cont_lock),
            "3kg_shf25_67Nm": max_reach_for_payload(3.0, lim_shf25_l10),
            "3kg_dyn2_peak": max_reach_for_payload(3.0, lim_dyn2_peak),
            "3kg_dyn5_peak": max_reach_for_payload(3.0, lim_dyn5_peak),
            "4kg_cont_locked": max_reach_for_payload(4.0, lim_cont_lock),
            "4kg_shf25_67Nm": max_reach_for_payload(4.0, lim_shf25_l10),
            "4kg_dyn5_peak": max_reach_for_payload(4.0, lim_dyn5_peak),
        },
        "full_extension_audit": {
            "r_flange_m": FLANGE_MAX,
            "r_tcp_m": TCP_MAX,
            "j2_static_Nm": j2_static_full,
            "j4_static_Nm": j4_static_full,
            "j6_static_Nm": j6_static_full,
            "j2_rotor_armature_torque_2mps2_Nm": round(j2_armature_torque_2, 3),
            "j2_rotor_armature_torque_5mps2_Nm": round(j2_armature_torque_5, 3),
            "cartesian_vertical_estop_5mps2_2kg": {
                "qacc_rad_s2": [round(float(x), 4) for x in qacc_c5_2],
                "tau_Nm": [round(float(x), 4) for x in tau_c5_2],
            },
            "cartesian_vertical_estop_5mps2_3kg": {
                "qacc_rad_s2": [round(float(x), 4) for x in qacc_c5_3],
                "tau_Nm": [round(float(x), 4) for x in tau_c5_3],
            },
            "eccentric_payload_roll_note": ecc_note,
            "warnings": [],
        },
    }


def compute_stiffness_deflection(mujoco_res: dict[str, Any]) -> dict[str, Any]:
    """Analytical Euler-Bernoulli composite-beam + torsional strain-wave joint compliance."""
    inertia_data = json.loads(INERTIA_PATH.read_text(encoding="utf-8"))
    upper_mesh = _read_mesh_section_dims("link3_upper_arm__mat_carbon.obj")
    fore_mesh = _read_mesh_section_dims("link5_forearm__mat_carbon.obj")

    # Point-mass list distal to J2 in horizontal extension for v2.4 (860 mm flange)
    def build_links(d3: float, d5: float, d7: float, scale_tube: float):
        # Match actual ee_arm7_pro.xml joint offsets proportionally for v2.2 comparison
        s_u = d3 / D3
        s_f = d5 / D5
        s_w = d7 / D7
        x_j2 = 0.0
        x_j3 = 0.155 * s_u
        x_j4 = d3
        x_j5 = d3 + 0.145 * s_f
        x_j6 = d3 + d5
        x_j7 = d3 + d5 + 0.065 * s_w
        x_flange = d3 + d5 + d7
        x_tcp = x_flange + TCP_OFFSET

        # Masses from ee_arm7_pro_inertia.json (unchanged joint hardware; CFRP scaled slightly)
        masses = [
            (x_j2 + inertia_data["link2_arm_root"]["com"][2] * s_u, inertia_data["link2_arm_root"]["mass"]),
            (x_j3 + inertia_data["link3_upper_arm"]["com"][2] * s_u, inertia_data["link3_upper_arm"]["mass"] * (0.65 + 0.35 * scale_tube)),
            (x_j4 + inertia_data["link4_elbow"]["com"][2] * s_f, inertia_data["link4_elbow"]["mass"]),
            (x_j5 + inertia_data["link5_forearm"]["com"][2] * s_f, inertia_data["link5_forearm"]["mass"] * (0.65 + 0.35 * scale_tube)),
            (x_j6 + inertia_data["link6_wrist"]["com"][2] * s_w, inertia_data["link6_wrist"]["mass"]),
            (x_j7 + inertia_data["link7_flange"]["com"][2] * s_w, inertia_data["link7_flange"]["mass"]),
            (x_flange + inertia_data["gripper_base"]["com"][2], inertia_data["gripper_base"]["mass"]),
            (x_flange + 0.048 + inertia_data["left_finger"]["com"][2], 2.0 * inertia_data["left_finger"]["mass"]),
        ]
        # Exact carbon tube spans from OBJ meshes (scaled proportionally for v2.2)
        u_tube = (x_j3 + upper_mesh["z_min_m"] * s_u, x_j3 + upper_mesh["z_max_m"] * s_u)
        f_tube = (x_j5 + fore_mesh["z_min_m"] * s_f, x_j5 + fore_mesh["z_max_m"] * s_f)
        # Equivalent full-link beam spans (excluding rigid hub core, upper bound for bending)
        u_eff = (x_j2 + 0.055, x_j4 - 0.055)
        f_eff = (x_j4 + 0.048, x_j6 - 0.045)
        return {
            "d3": d3, "d5": d5, "d7": d7,
            "x_j2": x_j2, "x_j4": x_j4, "x_j6": x_j6,
            "x_flange": x_flange, "x_tcp": x_tcp,
            "masses": masses,
            "u_tube": u_tube, "f_tube": f_tube,
            "u_eff": u_eff, "f_eff": f_eff,
        }

    # Note: v2.2 700 mm flange breakdown (assumed proportional split: d3=0.320, d5=0.300, d7=0.080)
    configs = {
        "v2.2_700mm": build_links(0.320, 0.300, 0.080, scale_tube=0.81),
        "v2.4_860mm": build_links(D3, D5, D7, scale_tube=1.00),
    }

    # Typical strain-wave gear torsional stiffness [N*m/rad]
    # Note: includes typical catalog gear stiffness + modest series compliance from link-side torque sensor
    Kt_sets = {
        "low_w_sensor": {"J2": 25000.0, "J4": 16000.0, "J6": 10000.0},
        "nominal": {"J2": 35000.0, "J4": 22000.0, "J6": 12000.0},
        "high_gear_only": {"J2": 47000.0, "J4": 29000.0, "J6": 16000.0},
    }

    def moment_at(x: float, masses: list[tuple[float, float]], payload_kg: float, x_tcp: float) -> float:
        m = payload_kg * G * max(0.0, x_tcp - x)
        for xm, mm in masses:
            if xm > x:
                m += mm * G * (xm - x)
        return m

    def integrate_beam_deflection(
        cfg: dict[str, Any], payload_kg: float, E_eff_Pa: float, t_wall_m: float, use_eff_span: bool = False, orient: str = "yy"
    ) -> dict[str, float]:
        x_tcp = cfg["x_tcp"]
        xs = np.linspace(0.0, x_tcp, 2001)
        dx = xs[1] - xs[0]
        I_u_yy, I_u_xx, A_u = _ellipse_I(upper_mesh["od_x_m"], upper_mesh["od_y_m"], t_wall_m)
        I_f_yy, I_f_xx, A_f = _ellipse_I(fore_mesh["od_x_m"], fore_mesh["od_y_m"], t_wall_m)
        I_u = I_u_yy if orient == "yy" else I_u_xx
        I_f = I_f_yy if orient == "yy" else I_f_xx

        u0, u1 = cfg["u_eff"] if use_eff_span else cfg["u_tube"]
        f0, f1 = cfg["f_eff"] if use_eff_span else cfg["f_tube"]

        delta_u = 0.0
        delta_f = 0.0
        for i, x in enumerate(xs):
            w = 0.5 if (i == 0 or i == len(xs) - 1) else 1.0
            Mx = moment_at(float(x), cfg["masses"], payload_kg, x_tcp)
            if u0 <= x <= u1:
                delta_u += w * (Mx / (E_eff_Pa * I_u)) * (x_tcp - float(x)) * dx
            elif f0 <= x <= f1:
                delta_f += w * (Mx / (E_eff_Pa * I_f)) * (x_tcp - float(x)) * dx

        return {
            "upper_mm": delta_u * 1e3,
            "fore_mm": delta_f * 1e3,
            "total_tube_mm": (delta_u + delta_f) * 1e3,
            "I_upper_m4": I_u,
            "I_fore_m4": I_f,
            "A_upper_m2": A_u,
            "A_fore_m2": A_f,
        }

    def joint_windup_deflection(cfg: dict[str, Any], payload_kg: float, Kt_map: dict[str, float]) -> dict[str, float]:
        x_tcp = cfg["x_tcp"]
        out = {}
        tot = 0.0
        for jn, xj in [("J2", cfg["x_j2"]), ("J4", cfg["x_j4"]), ("J6", cfg["x_j6"])]:
            tau_j = moment_at(xj, cfg["masses"], payload_kg, x_tcp)
            dtheta = tau_j / Kt_map[jn]
            dz = dtheta * (x_tcp - xj)
            out[f"{jn}_tau_Nm"] = tau_j
            out[f"{jn}_dtheta_mrad"] = dtheta * 1e3
            out[f"{jn}_dz_mm"] = dz * 1e3
            tot += dz
        out["total_joint_mm"] = tot * 1e3
        return out

    # Sanity-check our analytical torque magnitude for v2.4 vs exact MuJoCo static torque!
    mj_j2_2 = abs(mujoco_res["full_extension_audit"]["j2_static_Nm"]["2"])
    an_j2_2 = abs(moment_at(0.0, configs["v2.4_860mm"]["masses"], 2.0, configs["v2.4_860mm"]["x_tcp"]))
    torque_model_err_Nm = abs(an_j2_2 - mj_j2_2)

    # Full comparison matrix: v2.2 vs v2.4, payloads 0/2/3 kg, walls 2/3/4 mm, E=65/75/85 GPa
    wall_thicknesses_mm = [2.0, 3.0, 4.0]
    E_list_GPa = [65.0, 75.0, 85.0]
    E_nom = 75e9

    matrix = {}
    for cfg_name, cfg in configs.items():
        cfg_out = {}
        for mp in [0.0, 2.0, 3.0]:
            mp_key = f"{int(mp)}kg"
            # Wall sweep at nominal E = 75 GPa
            walls = {}
            for tw_mm in wall_thicknesses_mm:
                tw = tw_mm * 1e-3
                b_bare = integrate_beam_deflection(cfg, mp, E_nom, tw, use_eff_span=False, orient="yy")
                b_eff = integrate_beam_deflection(cfg, mp, E_nom, tw, use_eff_span=True, orient="yy")
                b_bare_xx = integrate_beam_deflection(cfg, mp, E_nom, tw, use_eff_span=False, orient="xx")
                walls[f"{tw_mm:.1f}mm"] = {
                    "bare_tube_upper_mm": round(b_bare["upper_mm"], 4),
                    "bare_tube_fore_mm": round(b_bare["fore_mm"], 4),
                    "bare_tube_total_mm": round(b_bare["total_tube_mm"], 4),
                    "bare_tube_rotated_q3_90_total_mm": round(b_bare_xx["total_tube_mm"], 4),
                    "equiv_full_link_upper_mm": round(b_eff["upper_mm"], 4),
                    "equiv_full_link_fore_mm": round(b_eff["fore_mm"], 4),
                    "equiv_full_link_total_mm": round(b_eff["total_tube_mm"], 4),
                }
            # E sweep at 3.0 mm nominal wall
            E_sweep = {}
            for egpa in E_list_GPa:
                be = integrate_beam_deflection(cfg, mp, egpa * 1e9, 3.0e-3, use_eff_span=True, orient="yy")
                E_sweep[f"{int(egpa)}GPa"] = round(be["total_tube_mm"], 4)
            # Joint windup under low / nominal / high Kt
            joints = {}
            for kt_name, kt_map in Kt_sets.items():
                jw = joint_windup_deflection(cfg, mp, kt_map)
                joints[kt_name] = {k: round(v, 4) for k, v in jw.items()}
            cfg_out[mp_key] = {
                "beam_wall_sweep_E75GPa": walls,
                "beam_E_sweep_t3mm_equiv_span_mm": E_sweep,
                "joint_windup": joints,
                "total_nominal_t3mm_bare_mm": round(
                    walls["3.0mm"]["bare_tube_total_mm"] + joints["nominal"]["total_joint_mm"], 4
                ),
                "total_nominal_t3mm_equiv_mm": round(
                    walls["3.0mm"]["equiv_full_link_total_mm"] + joints["nominal"]["total_joint_mm"], 4
                ),
            }
        # Incremental sag caused ONLY by adding payload on top of arm self-weight
        for mp_key in ["2kg", "3kg"]:
            for mode, bkey in [("bare", "bare_tube_total_mm"), ("equiv", "equiv_full_link_total_mm")]:
                d_tot = cfg_out[mp_key]["beam_wall_sweep_E75GPa"]["3.0mm"][bkey] + cfg_out[mp_key]["joint_windup"]["nominal"]["total_joint_mm"]
                d_0 = cfg_out["0kg"]["beam_wall_sweep_E75GPa"]["3.0mm"][bkey] + cfg_out["0kg"]["joint_windup"]["nominal"]["total_joint_mm"]
                cfg_out[mp_key][f"incremental_sag_vs_0kg_t3mm_{mode}_mm"] = round(d_tot - d_0, 4)
                # First-order natural frequency estimate from static deflection (Rayleigh approx: f ~ 1/(2pi) sqrt(g / d_eff))
                d_eff_m = max(1e-6, d_tot * 1e-3)
                cfg_out[mp_key][f"est_nat_freq_Hz_t3mm_{mode}"] = round(math.sqrt(G / d_eff_m) / (2.0 * math.pi), 2)
        matrix[cfg_name] = cfg_out

    # Bending stress check at root of upper-arm CFRP tube (t = 2.0, 3.0, 4.0 mm, v2.4, 3 kg)
    cfrp_stress = {}
    cfg24 = configs["v2.4_860mm"]
    M_u_root_3kg = moment_at(cfg24["u_tube"][0], cfg24["masses"], 3.0, cfg24["x_tcp"])
    for tw_mm in wall_thicknesses_mm:
        I_yy, _, _ = _ellipse_I(upper_mesh["od_x_m"], upper_mesh["od_y_m"], tw_mm * 1e-3)
        sigma_MPa = (M_u_root_3kg * (0.5 * upper_mesh["od_x_m"]) / I_yy) * 1e-6
        cfrp_stress[f"{tw_mm:.1f}mm"] = round(sigma_MPa, 2)

    return {
        "source": "Analytical Euler-Bernoulli piecewise composite beam + strain-wave torsional compliance (NOT 3D FEA)",
        "caveat": (
            "1D beam theory omits 7075-T6 aluminum yoke bending, bolted-flange shear, adhesive bondline "
            "compliance, and cross-roller bearing moment tilt (Km). Full 3D FEA + prototype modal test "
            "are mandatory before production tooling."
        ),
        "actual_cfrp_mesh_cross_sections": {
            "upper_arm_link3": upper_mesh,
            "forearm_link5": fore_mesh,
        },
        "v2_2_geometry_assumption": "d3=0.320, d5=0.300, d7=0.080 -> 0.700 m flange / 0.815 m TCP (proportional split)",
        "analytical_vs_mujoco_j2_2kg_err_Nm": round(torque_model_err_Nm, 6),
        "cfrp_modulus_nominal_GPa": 75.0,
        "cfrp_modulus_band_GPa": E_list_GPa,
        "wall_thicknesses_mm": wall_thicknesses_mm,
        "joint_stiffness_Kt_sets_Nm_per_rad": Kt_sets,
        "joint_stiffness_source_note": (
            "Harmonic Drive SHF catalog typical piecewise ranges: SHF-20 (K1=16, K2=25, K3=29 kN*m/rad, "
            "rated 40 N*m), SHF-17 (K1=10, K2=14, K3=16 kN*m/rad, rated 24 N*m). Size-25 class nominal "
            "system Kt=35 kN*m/rad (25-47 kN*m/rad sensitivity) conservatively accounts for series "
            "compliance of the link-side torque sensor and housing."
        ),
        "upper_arm_root_bending_stress_3kg_MPa": cfrp_stress,
        "cfrp_allowable_design_note": "Quasi-isotropic T700/T800 laminate typical static compressive/bending design allowable ~300-450 MPa (SF > 10x on tube bending alone; local bearing/bondline stress dominates).",
        "results": matrix,
    }


def compute_thermal_rc(mujoco_res: dict[str, Any]) -> dict[str, Any]:
    """60-minute two-node lumped-parameter thermal RC model for J2 and J4 continuous hold.

    Two nodes:
      - Winding node T_w (copper + potting)
      - Housing node T_h (7075-T6 aluminum carrier + stator iron + reducer)
    Includes temperature-dependent copper resistance R(T_w) = R_25 * [1 + alpha_cu * (T_w - 25)].
    Convention: 3-phase Y-connected RMS current, P_cu = 3 * I_rms^2 * R_ph = (tau_m / K_m)^2 * (R(T_w)/R_25).
    """
    T_amb = 25.0
    alpha_cu = 0.00393  # /K copper resistance temp coefficient
    t_end = 3600.0  # 60 minutes
    dt = 1.0
    n_steps = int(t_end / dt) + 1
    times_min = np.linspace(0.0, 60.0, n_steps)

    # Realistic frameless PMSM + 100:1 strain-wave joint parameters
    # J2 reference: Kollmorgen TBM2G-08513 (Km=0.271 N*m/sqrt(W), official Rth,w-a=3.40 K/W)
    #   - Passive sealed ceramic-shrouded joint: R_wh=0.90, R_ha=3.20 (total 4.10 K/W)
    #   - Housing-conducted anodized fin cooling: R_wh=0.70, R_ha=1.65 (total 2.35 K/W)
    # J4 reference: compact Ø70 mm frameless class (Km=0.165 N*m/sqrt(W))
    joints_thermal = {
        "J2": {
            "tau_2kg_Nm": abs(mujoco_res["full_extension_audit"]["j2_static_Nm"]["2"]),
            "tau_3kg_Nm": abs(mujoco_res["full_extension_audit"]["j2_static_Nm"]["3"]),
            "ratio_N": 100.0,
            "K_t_Nm_per_Arms": 0.175,
            "R_ph_25C_ohm": 0.139,  # Km = 0.175 / sqrt(3*0.139) = 0.271 N*m/sqrt(W)
            "K_m_25C_Nm_per_sqrtW": 0.175 / math.sqrt(3.0 * 0.139),
            "C_w_J_per_K": 130.0,
            "C_h_J_per_K": 820.0,
            "R_wh_passive_K_per_W": 0.90,
            "R_wh_fin_K_per_W": 0.70,
            "R_ha_passive_K_per_W": 3.20,
            "R_ha_fin_K_per_W": 1.65,
            "P_elec_brake_W": 7.0,  # ~5 W energized fail-safe brake release + ~2 W drive/encoder quiescent
            "P_gear_slow_motion_W_per_Nm": 0.055,  # at avg 0.2 rad/s, eta~0.78 -> ~0.056 W/(N*m)
            "motor_ref": "Kollmorgen TBM2G-08513 class (Km=0.271 N*m/sqrt(W), official Rth,w-a=3.40 K/W)",
            # Compact pancake sensitivity check (TBM2G-08508, Km=0.203 N*m/sqrt(W), Rth,w-a=3.60 K/W)
            "Km_compact_25C": 0.203,
        },
        "J4": {
            "tau_2kg_Nm": abs(mujoco_res["full_extension_audit"]["j4_static_Nm"]["2"]),
            "tau_3kg_Nm": abs(mujoco_res["full_extension_audit"]["j4_static_Nm"]["3"]),
            "ratio_N": 100.0,
            "K_t_Nm_per_Arms": 0.125,
            "R_ph_25C_ohm": 0.191,  # Km = 0.125 / sqrt(3*0.191) = 0.165 N*m/sqrt(W)
            "K_m_25C_Nm_per_sqrtW": 0.125 / math.sqrt(3.0 * 0.191),
            "C_w_J_per_K": 75.0,
            "C_h_J_per_K": 520.0,
            "R_wh_passive_K_per_W": 1.15,
            "R_wh_fin_K_per_W": 0.90,
            "R_ha_passive_K_per_W": 3.80,
            "R_ha_fin_K_per_W": 2.00,
            "P_elec_brake_W": 5.0,  # ~3.5 W brake release + ~1.5 W drive/encoder quiescent
            "P_gear_slow_motion_W_per_Nm": 0.055,
            "motor_ref": "Compact Ø70mm frameless class (Km=0.165 N*m/sqrt(W), 48V frameless)",
            "Km_compact_25C": 0.130,
        },
    }

    def simulate_rc(
        tau_out: float,
        p: dict[str, Any],
        R_wh: float,
        R_ha: float,
        Km_25: float | None = None,
        include_gear_slow_motion: bool = False,
    ) -> dict[str, Any]:
        tau_abs = abs(tau_out)
        km = Km_25 if Km_25 is not None else p["K_m_25C_Nm_per_sqrtW"]
        tau_m = tau_abs / p["ratio_N"]
        P_cu_25 = (tau_m / km) ** 2
        P_gear = (tau_abs * p["P_gear_slow_motion_W_per_Nm"]) if include_gear_slow_motion else 0.0
        P_elec = p["P_elec_brake_W"]

        Tw = T_amb
        Th = T_amb
        Tw_hist = np.zeros(n_steps)
        Th_hist = np.zeros(n_steps)
        Pcu_hist = np.zeros(n_steps)
        Cw = p["C_w_J_per_K"]
        Ch = p["C_h_J_per_K"]
        Rwh = R_wh

        def rhs(tw_val: float, th_val: float) -> tuple[float, float, float]:
            p_cu = P_cu_25 * (1.0 + alpha_cu * (tw_val - 25.0))
            dtw = (p_cu - (tw_val - th_val) / Rwh) / Cw
            dth = ((tw_val - th_val) / Rwh + P_gear + P_elec - (th_val - T_amb) / R_ha) / Ch
            return dtw, dth, p_cu

        # Classic RK4 integration (dt = 1 s)
        for i in range(n_steps):
            Tw_hist[i] = Tw
            Th_hist[i] = Th
            _, _, pcu_now = rhs(Tw, Th)
            Pcu_hist[i] = pcu_now
            if i == n_steps - 1:
                break
            k1w, k1h, _ = rhs(Tw, Th)
            k2w, k2h, _ = rhs(Tw + 0.5 * dt * k1w, Th + 0.5 * dt * k1h)
            k3w, k3h, _ = rhs(Tw + 0.5 * dt * k2w, Th + 0.5 * dt * k2h)
            k4w, k4h, _ = rhs(Tw + dt * k3w, Th + dt * k3h)
            Tw += (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
            Th += (dt / 6.0) * (k1h + 2.0 * k2h + 2.0 * k3h + k4h)

        # Analytical steady-state equilibrium check (with alpha_cu feedback!)
        # Tw_ss - T_amb = P_cu(Tw_ss)*(Rwh+Rha) + (P_gear+P_elec)*Rha
        R_tot = Rwh + R_ha
        denom = 1.0 - P_cu_25 * alpha_cu * R_tot
        if denom > 0.0:
            dTw_ss = (P_cu_25 * R_tot + (P_gear + P_elec) * R_ha) / denom
            Tw_ss = T_amb + dTw_ss
            Th_ss = T_amb + (P_cu_25 * (1.0 + alpha_cu * dTw_ss) + P_gear + P_elec) * R_ha
        else:
            Tw_ss = float("inf")  # thermal runaway!
            Th_ss = float("inf")

        # Downsample curve every 60 s (61 points) for compact JSON
        idx = np.arange(0, n_steps, 60)
        return {
            "tau_out_Nm": round(tau_abs, 3),
            "tau_motor_Nm": round(tau_m, 4),
            "I_rms_A": round(tau_m / p["K_t_Nm_per_Arms"], 3) if Km_25 is None else None,
            "Km_25C": round(km, 4),
            "R_wh_K_per_W": R_wh,
            "R_ha_K_per_W": R_ha,
            "R_total_K_per_W": round(R_tot, 3),
            "P_cu_25C_W": round(P_cu_25, 3),
            "P_cu_60min_W": round(float(Pcu_hist[-1]), 3),
            "P_elec_brake_W": P_elec,
            "P_gear_loss_W": round(P_gear, 3),
            "P_total_60min_W": round(float(Pcu_hist[-1] + P_elec + P_gear), 3),
            "Tw_60min_C": round(float(Tw_hist[-1]), 2),
            "Th_60min_C": round(float(Th_hist[-1]), 2),
            "Tw_steady_state_C": round(float(Tw_ss), 2) if math.isfinite(Tw_ss) else None,
            "Th_steady_state_C": round(float(Th_ss), 2) if math.isfinite(Th_ss) else None,
            "thermal_runaway": not math.isfinite(Tw_ss),
            "t_min": [int(t) for t in times_min[idx]],
            "Tw_C": [round(float(x), 2) for x in Tw_hist[idx]],
            "Th_C": [round(float(x), 2) for x in Th_hist[idx]],
        }

    scenarios = {}
    for jn, p in joints_thermal.items():
        j_out = {}
        rwp = p["R_wh_passive_K_per_W"]
        rwf = p["R_wh_fin_K_per_W"]
        rhp = p["R_ha_passive_K_per_W"]
        rhf = p["R_ha_fin_K_per_W"]
        for mp_label, tau_val in [("2kg_hold", p["tau_2kg_Nm"]), ("3kg_hold", p["tau_3kg_Nm"])]:
            j_out[mp_label] = {
                "passive_sealed": simulate_rc(tau_val, p, rwp, rhp),
                "fin_cooled": simulate_rc(tau_val, p, rwf, rhf),
                "passive_compact_motor": simulate_rc(tau_val, p, rwp, rhp, Km_25=p["Km_compact_25C"]),
                "fin_compact_motor": simulate_rc(tau_val, p, rwf, rhf, Km_25=p["Km_compact_25C"]),
                "passive_slow_duty_0p2rads": simulate_rc(tau_val, p, rwp, rhp, include_gear_slow_motion=True),
                "fin_slow_duty_0p2rads": simulate_rc(tau_val, p, rwf, rhf, include_gear_slow_motion=True),
            }
        # Also include worst-case continuous rating check (holding at rated cont torque 78 / 40 N*m)
        tau_rated = 78.0 if jn == "J2" else 40.0
        j_out["rated_cont_torque_check"] = {
            "passive_sealed": simulate_rc(tau_rated, p, rwp, rhp),
            "fin_cooled": simulate_rc(tau_rated, p, rwf, rhf),
            "passive_compact_motor": simulate_rc(tau_rated, p, rwp, rhp, Km_25=p["Km_compact_25C"]),
        }
        scenarios[jn] = {
            "parameters": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()},
            "cases": j_out,
        }

    return {
        "source": "Analytical 2-node lumped-parameter thermal RC network with copper tempco (alpha_cu=0.00393/K)",
        "T_amb_C": T_amb,
        "duration_min": 60,
        "safe_continuous_winding_band_C": [85.0, 100.0],
        "class_F_insulation_limit_C": 155.0,
        "note": (
            "Pure static hold produces ~0 mechanical gear friction loss, BUT an energized spring-applied "
            "fail-safe brake draws ~3.5-5 W continuously when released, plus ~1.5-2 W drive/encoder quiescent loss. "
            "Slow-motion duty (0.2 rad/s, eta~0.78) adds reducer friction loss P_gear. Steady-state thresholds "
            "target 85-100 C winding (conservative margin for integrated servo electronics/encoders/Class-F life)."
        ),
        "joints": scenarios,
    }


def collect_warnings(mj: dict[str, Any], st: dict[str, Any], th: dict[str, Any]) -> list[str]:
    w = []
    fe = mj["full_extension_audit"]
    # 1. SHF-25 vs locked J2 continuous rating
    if TAU_CONT[1] > SHF25_RATED:
        w.append(
            f"J2 锁定连续力矩 {TAU_CONT[1]:.0f} N·m 高于 SHF-25-100-2UH L10 额定力矩 {SHF25_RATED:.0f} N·m "
            f"(超额 +{(TAU_CONT[1]-SHF25_RATED)/SHF25_RATED*100:.1f}%)；需降额至 67 N·m 或升级至 SHF-32 / SHG-25。"
        )
    # 2. Full-extension torques
    j2_2 = abs(fe["j2_static_Nm"]["2"])
    j2_3 = abs(fe["j2_static_Nm"]["3"])
    j2_d5_2 = mj["dyn_5mps2_peak_torques_Nm"]["2"][-1][1]
    j2_d5_3 = mj["dyn_5mps2_peak_torques_Nm"]["3"][-1][1]
    w.append(
        f"满臂展 (0.860 m 法兰 / 0.975 m TCP) |J2| 静力矩: 2 kg = {j2_2:.1f} N·m ({j2_2/SHF25_RATED*100:.1f}% SHF-25 L10), "
        f"3 kg = {j2_3:.1f} N·m ({j2_3/SHF25_RATED*100:.1f}% SHF-25 L10); "
        f"5 m/s² 急停峰值: 2 kg = {j2_d5_2:.1f} N·m, 3 kg = {j2_d5_3:.1f} N·m (锁定峰值 160 N·m / SHF-25 重复峰值 157 N·m)。"
    )
    # 3. Check 3 kg max reach under SHF-25 and dyn5
    mr = mj["max_flange_reach_for_payload_m"]
    if mr["3kg_shf25_67Nm"] is not None and mr["3kg_shf25_67Nm"] < FLANGE_MAX:
        w.append(f"受限于 SHF-25 67 N·m 额定线，3 kg 连续保持最大水平法兰臂展仅为 {mr['3kg_shf25_67Nm']:.2f} m。")
    if mr["3kg_dyn5_peak"] is not None and mr["3kg_dyn5_peak"] < FLANGE_MAX:
        w.append(f"计入电机转子 armature 后，5 m/s² 急停下 3 kg 安全最大水平法兰臂展为 {mr['3kg_dyn5_peak']:.2f} m。")
    # 4. J4/J6 SHF mismatch check
    if TAU_PEAK[3] > SHF20_REPEATED_PEAK:
        w.append(f"J4 锁定峰值 {TAU_PEAK[3]:.0f} N·m 略超 SHF-20-100-2UH 重复峰值 {SHF20_REPEATED_PEAK:.0f} N·m。")
    w.append(
        f"J6 锁定连续 {TAU_CONT[5]:.0f} N·m 超出 SHF-14-100-2UH 额定 {SHF14_RATED:.1f} N·m，必须选用 SHF-17 (额定 {SHF17_RATED:.0f} N·m) 以上规格。"
    )
    # 5. Deflection summary warning
    d24_2 = st["results"]["v2.4_860mm"]["2kg"]
    d24_3 = st["results"]["v2.4_860mm"]["3kg"]
    d22_3 = st["results"]["v2.2_700mm"]["3kg"]
    w.append(
        f"满展总垂度(t=3mm, 等效跨度+标称齿轮柔度): v2.2/3kg={d22_3['total_nominal_t3mm_equiv_mm']:.2f} mm vs "
        f"v2.4/2kg={d24_2['total_nominal_t3mm_equiv_mm']:.2f} mm, v2.4/3kg={d24_3['total_nominal_t3mm_equiv_mm']:.2f} mm。"
        f"谐波扭转柔度占主导，且不含铝叉臂/轴承座 3D FEA 变形。"
    )
    # 6. Thermal warning (strictly data-driven!)
    def _band_tag(temp_c: float) -> str:
        if temp_c > 100.0:
            return "超过 100°C 警戒上限"
        if temp_c >= 85.0:
            return "进入 85–100°C 降额带"
        return "低于 85°C 安全裕度内"

    j2_t = th["joints"]["J2"]["cases"]
    j2_3_pass_ss = j2_t["3kg_hold"]["passive_sealed"]["Tw_steady_state_C"]
    j2_3_fin_ss = j2_t["3kg_hold"]["fin_cooled"]["Tw_steady_state_C"]
    j2_3_cmp_pass_ss = j2_t["3kg_hold"]["passive_compact_motor"]["Tw_steady_state_C"]
    j2_3_slow_pass_ss = j2_t["3kg_hold"]["passive_slow_duty_0p2rads"]["Tw_steady_state_C"]
    w.append(
        f"J2 3 kg 满展稳态绕组温升(T_amb=25°C, 含5W抱闸+2W驱动, 参考 TBM2G-08513 级 Rth=4.10/2.35 K/W): "
        f"标称密封={j2_3_pass_ss:.1f}°C ({_band_tag(j2_3_pass_ss)}) / 鳍片={j2_3_fin_ss:.1f}°C ({_band_tag(j2_3_fin_ss)}); "
        f"0.2 rad/s 慢速往复密封={j2_3_slow_pass_ss:.1f}°C ({_band_tag(j2_3_slow_pass_ss)}); "
        f"若误选薄型盘式 Km=0.203 密封达 {j2_3_cmp_pass_ss:.1f}°C ({_band_tag(j2_3_cmp_pass_ss)})。"
    )
    # 7. J2 rated cont torque thermal check
    j2_rated_pass = j2_t["rated_cont_torque_check"]["passive_sealed"]["Tw_steady_state_C"]
    j2_rated_fin = j2_t["rated_cont_torque_check"]["fin_cooled"]["Tw_steady_state_C"]
    j2_rated_cmp = j2_t["rated_cont_torque_check"]["passive_compact_motor"]["Tw_steady_state_C"]
    w.append(
        f"若 J2 长期保持在锁定连续力矩 78 N·m: 标称密封={j2_rated_pass:.1f}°C ({_band_tag(j2_rated_pass)}), "
        f"鳍片={j2_rated_fin:.1f}°C ({_band_tag(j2_rated_fin)}), 薄型 Km=0.203 密封={j2_rated_cmp:.1f}°C ({_band_tag(j2_rated_cmp)})。"
    )
    # 8. J4 level reach kinematic limit
    w.append(
        f"J4 机械限位 ±140° 下，保持法兰水平的最短半径为 {mj['model_facts']['r_flange_level_min_j4_limit_m']:.3f} m；"
        f"0.20–0.36 m 区间须俯仰收腕 (q6 下折) 方可达及。"
    )
    return w


def run_compute() -> None:
    ENG_DIR.mkdir(parents=True, exist_ok=True)
    mj = compute_mujoco_sweep()
    st = compute_stiffness_deflection(mj)
    th = compute_thermal_rc(mj)
    warnings = collect_warnings(mj, st, th)
    mj["full_extension_audit"]["warnings"] = warnings

    payload = {
        "meta": {
            "robot": "EE-Arm7 Pro (v2.4)",
            "generated_by": "engineering/analyze_stiffness_thermal_payload.py",
            "units": "SI (m, kg, N, N*m, rad, s, W, K/W, C) unless field suffix indicates otherwise",
        },
        "summary_warnings": warnings,
        "mujoco_torque_and_payload": mj,
        "stiffness_and_deflection": st,
        "thermal_rc_60min": th,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    print("\n=== KEY HONEST FINDINGS ===")
    for i, item in enumerate(warnings, 1):
        print(f"  [{i}] {item}")
    fe = mj["full_extension_audit"]
    print(f"\nJacobian cross-check max err: {mj['model_facts']['jacobian_static_crosscheck_max_err_Nm']:.2e} N*m")
    print(f"Analytical vs MuJoCo J2@2kg err: {st['analytical_vs_mujoco_j2_2kg_err_Nm']:.6f} N*m")
    print("Full-extension J2 static (0/1/2/3/4 kg):", fe["j2_static_Nm"])
    print("Full-extension J4 static (0/1/2/3/4 kg):", fe["j4_static_Nm"])
    print("Full-extension J2 5m/s² E-stop (with arm, 2/3 kg):",
          mj["dyn_5mps2_peak_torques_Nm"]["2"][-1][1],
          mj["dyn_5mps2_peak_torques_Nm"]["3"][-1][1])
    print("Full-extension J2 5m/s² E-stop (no arm,   2/3 kg):",
          mj["dyn_5mps2_noarm_torques_Nm"]["2"][-1][1],
          mj["dyn_5mps2_noarm_torques_Nm"]["3"][-1][1])
    print("J2 armature share at 5m/s²:", fe["j2_rotor_armature_torque_5mps2_Nm"], "N*m")


def run_plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.ticker import MultipleLocator

    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    mj = data["mujoco_torque_and_payload"]
    st = data["stiffness_and_deflection"]
    th = data["thermal_rc_60min"]

    # Clean CJK font selection
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Microsoft YaHei", "WenQuanYi Micro Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # Palette (Datawhale blue accent + restrained high-contrast engineering colors)
    DW_BLUE = "#246CB4"
    DW_DARK = "#163E6B"
    ORANGE = "#D96B27"
    RED = "#C0392B"
    TEAL = "#1B7F79"
    SLATE = "#5B6770"
    LIGHT_BG = "#F7F9FC"
    GRID = "#DCE3EC"

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.8), dpi=200)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL 1: Payload vs. Horizontal Flange Reach (MuJoCo 4.0.1 Exact)
    # =========================================================================
    ax = axes[0]
    ax.set_facecolor(LIGHT_BG)
    rf = np.array(mj["r_flanges_m"])
    c_lock = np.array(mj["payload_limit_curves_kg"]["cont_locked_ratings"])
    c_shf = np.array(mj["payload_limit_curves_kg"]["cont_with_shf25_67Nm_cap"])
    c_d2 = np.array(mj["payload_limit_curves_kg"]["peak_dyn_2mps2_with_armature"])
    c_d5 = np.array(mj["payload_limit_curves_kg"]["peak_dyn_5mps2_with_armature"])
    r_lim = mj["model_facts"]["r_flange_level_min_j4_limit_m"]

    # Shaded non-level tucked zone
    ax.axvspan(0.20, r_lim, color="#E8ECF2", alpha=0.85, zorder=0)
    ax.axvline(r_lim, color="#8D99AE", ls=":", lw=1.1, zorder=1)
    ax.text(0.28, 7.6, "J4 ±140° 收腕区\n(q6 下折, 非水平)", fontsize=7.4, color="#55606E",
            va="center", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F1F5F9", edgecolor="none", alpha=0.88))

    # Safe continuous SHF-25 region shading
    ax.fill_between(rf, 0, np.minimum(c_shf, 12.0), color=DW_BLUE, alpha=0.09, zorder=1)

    ax.plot(rf, np.minimum(c_lock, 12.0), color=DW_DARK, lw=2.3, ls="-", label="连续热限 (锁定 J2=78 N·m)", zorder=4)
    ax.plot(rf, np.minimum(c_shf, 12.0), color=DW_BLUE, lw=2.4, ls="--", label="SHF-25 额定 L10 (J2=67 N·m)", zorder=5)
    ax.plot(rf, np.minimum(c_d2, 12.0), color=TEAL, lw=2.0, ls="-.", label="峰值动态 a=2 m/s² (含转子惯量)", zorder=4)
    ax.plot(rf, np.minimum(c_d5, 12.0), color=RED, lw=2.2, ls="-", label="急停峰值 a=5 m/s² (含转子惯量)", zorder=5)

    # Target payload reference lines
    ax.axhline(2.0, color="#6B7280", ls=":", lw=1.0, zorder=2)
    ax.axhline(3.0, color=ORANGE, ls=":", lw=1.1, zorder=2)
    ax.text(0.208, 2.18, "2 kg 满臂标称", fontsize=7.8, color="#4B5563", va="bottom")
    ax.text(0.208, 3.18, "3 kg 标称负载", fontsize=7.8, color=ORANGE, va="bottom")

    # Subtle plateau limiting-joint labels
    ax.text(0.50, 5.62, "J6 14 N·m 限幅 (5.88 kg)", fontsize=7.0, color=DW_DARK, va="top", ha="center")
    ax.text(0.50, 8.50, "J6 30 N·m 限幅 (8.32 kg)", fontsize=7.0, color=RED, va="bottom", ha="center")

    # Key point annotations at full extension (0.86 m)
    ax.scatter([0.86, 0.86, 0.86], [c_shf[-1], c_d5[-1], c_lock[-1]],
               color=[DW_BLUE, RED, DW_DARK], s=38, zorder=6, edgecolor="white", linewidth=0.8)

    # Clean non-overlapping callout box placed in clear lower-middle gap
    ax.annotate(
        f"满展 0.86 m 极限负载\n"
        f"• 锁定连续: {c_lock[-1]:.2f} kg (J2 受限)\n"
        f"• SHF-25 67: {c_shf[-1]:.2f} kg (J2 受限)\n"
        f"• 5 m/s² 急停: {c_d5[-1]:.2f} kg (J4 受限)",
        xy=(0.86, c_shf[-1]), xytext=(0.455, 0.58),
        fontsize=7.6, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=DW_BLUE, lw=1.0, connectionstyle="arc3,rad=-0.10"),
        zorder=7,
    )

    ax.set_xlim(0.20, 0.88)
    ax.set_ylim(0, 12.0)
    ax.xaxis.set_major_locator(MultipleLocator(0.10))
    ax.yaxis.set_major_locator(MultipleLocator(2.0))
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("水平法兰臂展 R_flange (m)  [TCP = R + 0.115 m]", fontsize=9.8, fontweight="bold", color="#1F2937")
    ax.set_ylabel("最大允许末端负载 (kg)", fontsize=9.8, fontweight="bold", color="#1F2937")
    ax.set_title("① 负载-臂展包络 (MuJoCo 4.0.1 刚体逆动力学)", fontsize=11.0, fontweight="bold", color=DW_DARK, pad=10)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.tick_params(labelsize=8.8)

    # Secondary top axis showing TCP reach
    ax_top = ax.twiny()
    ax_top.set_xlim(0.20 + TCP_OFFSET, 0.88 + TCP_OFFSET)
    ax_top.xaxis.set_major_locator(MultipleLocator(0.15))
    ax_top.tick_params(labelsize=7.6, colors="#64748B")
    ax_top.set_xlabel("对应 TCP 水平距离 (m)", fontsize=8.0, color="#64748B", labelpad=4)

    # =========================================================================
    # PANEL 2: Tip Deflection Breakdown (Tube Bending vs. Joint Windup)
    # =========================================================================
    ax = axes[1]
    ax.set_facecolor(LIGHT_BG)

    cases = [
        ("v2.2\n700 mm\n2 kg", "v2.2_700mm", "2kg"),
        ("v2.2\n700 mm\n3 kg", "v2.2_700mm", "3kg"),
        ("v2.4\n860 mm\n2 kg", "v2.4_860mm", "2kg"),
        ("v2.4\n860 mm\n3 kg", "v2.4_860mm", "3kg"),
    ]
    x = np.arange(len(cases))
    w = 0.56

    beam_bare = []
    beam_extra = []
    j2_dz = []
    j4_dz = []
    j6_dz = []
    err_low = []
    err_high = []
    totals = []

    for _, cfg_k, mp_k in cases:
        rec = st["results"][cfg_k][mp_k]
        bb = rec["beam_wall_sweep_E75GPa"]["3.0mm"]["bare_tube_total_mm"]
        be = rec["beam_wall_sweep_E75GPa"]["3.0mm"]["equiv_full_link_total_mm"]
        jw = rec["joint_windup"]["nominal"]
        jw_lo = rec["joint_windup"]["high_gear_only"]["total_joint_mm"]  # stiffer -> lower deflection
        jw_hi = rec["joint_windup"]["low_w_sensor"]["total_joint_mm"]    # softer -> higher deflection
        beam_bare.append(bb)
        beam_extra.append(max(0.0, be - bb))
        j2_dz.append(jw["J2_dz_mm"])
        j4_dz.append(jw["J4_dz_mm"])
        j6_dz.append(jw["J6_dz_mm"])
        tot = be + jw["total_joint_mm"]
        totals.append(tot)
        err_low.append(jw["total_joint_mm"] - jw_lo)
        err_high.append(jw_hi - jw["total_joint_mm"])

    beam_bare = np.array(beam_bare)
    beam_extra = np.array(beam_extra)
    j2_dz = np.array(j2_dz)
    j4_dz = np.array(j4_dz)
    j6_dz = np.array(j6_dz)
    totals = np.array(totals)

    b0 = np.zeros_like(beam_bare)
    ax.bar(x, beam_bare, w, bottom=b0, color="#64748B", edgecolor="white", lw=0.6, label="CFRP 管身弯曲 (实测管段, t=3mm)", zorder=3)
    b1 = b0 + beam_bare
    ax.bar(x, beam_extra, w, bottom=b1, color="#94A3B8", edgecolor="white", lw=0.6, hatch="///", label="等效跨度增量 (含连接过渡保守)", zorder=3)
    b2 = b1 + beam_extra
    ax.bar(x, j2_dz, w, bottom=b2, color=DW_DARK, edgecolor="white", lw=0.6, label="J2 谐波扭转 (Kt=35 kN·m/rad)", zorder=3)
    b3 = b2 + j2_dz
    ax.bar(x, j4_dz, w, bottom=b3, color=DW_BLUE, edgecolor="white", lw=0.6, label="J4 谐波扭转 (Kt=22 kN·m/rad)", zorder=3)
    b4 = b3 + j4_dz
    ax.bar(x, j6_dz, w, bottom=b4, color="#5CA4DF", edgecolor="white", lw=0.6, label="J6 谐波扭转 (Kt=12 kN·m/rad)", zorder=3)

    # Error bars for Kt sensitivity (high_gear_only vs low_w_sensor)
    ax.errorbar(x, totals, yerr=[err_low, err_high], fmt="none", ecolor="#1F2937", elinewidth=1.3, capsize=4.5, capthick=1.2, zorder=5)

    # Direct total labels above error bars
    for i in range(len(x)):
        ax.text(x[i], totals[i] + err_high[i] + 0.08, f"{totals[i]:.2f} mm",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#111827")
        # Joint % inside J2 bar
        jpct = (j2_dz[i] + j4_dz[i] + j6_dz[i]) / totals[i] * 100.0
        ax.text(x[i], b2[i] + j2_dz[i] * 0.5, f"关节\n{jpct:.0f}%",
                ha="center", va="center", fontsize=6.9, color="white", fontweight="bold")

    # Small honest annotation about wall sweep & FEA
    t2_24_3 = st["results"]["v2.4_860mm"]["3kg"]["beam_wall_sweep_E75GPa"]["2.0mm"]["equiv_full_link_total_mm"]
    t4_24_3 = st["results"]["v2.4_860mm"]["3kg"]["beam_wall_sweep_E75GPa"]["4.0mm"]["equiv_full_link_total_mm"]
    ax.text(
        0.03, 0.96,
        f"E=75 GPa (t=2→4 mm 仅管弯曲: {t2_24_3:.2f}→{t4_24_3:.2f} mm)\n"
        f"误差棒: 关节 Kt 敏感区 (含力矩传感器→纯减速器)\n"
        f"⚠ 解析估算，不含铝叉臂/轴承座 3D FEA 变形",
        transform=ax.transAxes, fontsize=7.2, color="#334155", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
        zorder=6,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cases], fontsize=8.8, fontweight="bold", color="#1F2937")
    ax.set_ylim(0, max(totals + np.array(err_high)) * 1.44)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.grid(True, axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_ylabel("满水平臂展 TCP 静垂度分解 (mm)", fontsize=9.8, fontweight="bold", color="#1F2937")
    ax.set_title("② 管身弯曲 vs 谐波扭转柔度 (v2.2 vs v2.4)", fontsize=11.0, fontweight="bold", color=DW_DARK, pad=10)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.805), fontsize=7.1, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.tick_params(axis="y", labelsize=8.8)

    # =========================================================================
    # PANEL 3: 60-Minute Thermal RC Rise (J2 & J4 Full-Extension Hold)
    # =========================================================================
    ax = axes[2]
    ax.set_facecolor(LIGHT_BG)

    j2c = th["joints"]["J2"]["cases"]
    j4c = th["joints"]["J4"]["cases"]
    t_min = j2c["2kg_hold"]["passive_sealed"]["t_min"]

    # Safe margin band (85-100 C)
    ax.axhspan(85, 100, color=ORANGE, alpha=0.14, zorder=0)
    ax.axhline(85, color=ORANGE, ls="--", lw=1.0, zorder=1)
    ax.axhline(100, color=RED, ls="--", lw=1.1, zorder=1)
    ax.text(1.2, 86.2, "绕组/电子降额警戒带 (85–100 °C)", fontsize=7.4, color=ORANGE, fontweight="bold", va="bottom")

    # Curves (every curve cleanly separated; show both 60-min and steady-state Tw)
    ax.plot(t_min, j2c["rated_cont_torque_check"]["passive_compact_motor"]["Tw_C"], color="#7F1D1D", lw=2.0, ls=":",
            label=f"J2 78 N·m 薄型密封 (60m={j2c['rated_cont_torque_check']['passive_compact_motor']['Tw_60min_C']:.0f}° / 稳={j2c['rated_cont_torque_check']['passive_compact_motor']['Tw_steady_state_C']:.0f}°)", zorder=6)
    ax.plot(t_min, j2c["3kg_hold"]["passive_compact_motor"]["Tw_C"], color=RED, lw=2.2, ls="--",
            label=f"J2 3kg 薄型密封 (60m={j2c['3kg_hold']['passive_compact_motor']['Tw_60min_C']:.0f}° / 稳={j2c['3kg_hold']['passive_compact_motor']['Tw_steady_state_C']:.0f}°)", zorder=5)
    ax.plot(t_min, j2c["3kg_hold"]["passive_slow_duty_0p2rads"]["Tw_C"], color=ORANGE, lw=2.1, ls="-.",
            label=f"J2 3kg 慢速0.2rad/s 密封 (60m={j2c['3kg_hold']['passive_slow_duty_0p2rads']['Tw_60min_C']:.0f}° / 稳={j2c['3kg_hold']['passive_slow_duty_0p2rads']['Tw_steady_state_C']:.0f}°)", zorder=5)
    ax.plot(t_min, j2c["3kg_hold"]["passive_sealed"]["Tw_C"], color="#B45309", lw=2.2, ls="-",
            label=f"J2 3kg 标称密封 (60m={j2c['3kg_hold']['passive_sealed']['Tw_60min_C']:.0f}° / 稳={j2c['3kg_hold']['passive_sealed']['Tw_steady_state_C']:.0f}°)", zorder=4)
    ax.plot(t_min, j2c["2kg_hold"]["passive_sealed"]["Tw_C"], color="#EAB308", lw=1.9, ls="-",
            label=f"J2 2kg 标称密封 (60m={j2c['2kg_hold']['passive_sealed']['Tw_60min_C']:.0f}° / 稳={j2c['2kg_hold']['passive_sealed']['Tw_steady_state_C']:.0f}°)", zorder=3)
    ax.plot(t_min, j4c["3kg_hold"]["passive_sealed"]["Tw_C"], color=TEAL, lw=1.9, ls=":",
            label=f"J4 3kg 标称密封 (60m={j4c['3kg_hold']['passive_sealed']['Tw_60min_C']:.0f}° / 稳={j4c['3kg_hold']['passive_sealed']['Tw_steady_state_C']:.0f}°)", zorder=3)
    ax.plot(t_min, j2c["3kg_hold"]["fin_cooled"]["Tw_C"], color=DW_BLUE, lw=2.2, ls="-",
            label=f"J2 3kg 铝鳍片 (60m={j2c['3kg_hold']['fin_cooled']['Tw_60min_C']:.0f}° / 稳={j2c['3kg_hold']['fin_cooled']['Tw_steady_state_C']:.0f}°)", zorder=4)
    ax.plot(t_min, j2c["2kg_hold"]["fin_cooled"]["Tw_C"], color="#5CA4DF", lw=1.8, ls="--",
            label=f"J2 2kg 铝鳍片 (60m={j2c['2kg_hold']['fin_cooled']['Tw_60min_C']:.0f}° / 稳={j2c['2kg_hold']['fin_cooled']['Tw_steady_state_C']:.0f}°)", zorder=4)

    # Note box with key physics
    ax.text(
        0.98, 0.03,
        "双节点热 RC (T_amb=25°C, α_Cu=0.393%/K)\n"
        "J2 含 5W 抱闸释放 + 2W 驱动静态功耗\n"
        "TBM2G-08513 级 (Km=0.271, Rth=4.10/2.35 K/W)",
        transform=ax.transAxes, fontsize=6.9, color="#334155", va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CBD5E1", alpha=0.93),
        zorder=6,
    )

    ax.set_xlim(0, 60)
    ax.set_ylim(20, 146)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("满臂展连续悬停时间 (min)", fontsize=9.8, fontweight="bold", color="#1F2937")
    ax.set_ylabel("绕组温度 (°C)", fontsize=9.8, fontweight="bold", color="#1F2937")
    ax.set_title("③ 60 分钟绕组温升 (J2 & J4 水平满展)", fontsize=11.0, fontweight="bold", color=DW_DARK, pad=10)
    ax.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1", borderpad=0.45)
    ax.tick_params(labelsize=8.8)

    fig.suptitle(
        "EE-Arm7 Pro (v2.4 · 860 mm 法兰 / 975 mm TCP · 10.78 kg) — 负载包络、柔度分解与热温升量化审计",
        fontsize=13.2, fontweight="bold", color=DW_DARK, y=0.985,
    )
    fig.text(
        0.5, 0.012,
        "数据来源：左图 MuJoCo 4.0.1 刚体逆动力学 (gravcomp=0, ../ee_arm7_pro.xml)；中图/右图为解析工程模型（Euler-Bernoulli 复合梁 + 谐波扭转柔度 / 双节点热 RC 网络），原型加工前仍须完成 3D FEA 与实测温升标定。",
        ha="center", va="bottom", fontsize=7.8, color="#64748B",
    )

    plt.tight_layout(rect=[0.008, 0.036, 0.992, 0.945], w_pad=2.1)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compute", action="store_true", help="Run MuJoCo + analytical calculations and write JSON.")
    parser.add_argument("--plot", action="store_true", help="Render PNG chart from JSON.")
    args = parser.parse_args()
    if not args.compute and not args.plot:
        args.compute = True
        args.plot = True
    if args.compute:
        run_compute()
    if args.plot:
        run_plot()


if __name__ == "__main__":
    main()
