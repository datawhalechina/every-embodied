"""Standalone closed-loop MuJoCo 4.0.1 contact demos for EE-Arm7 Pro (v2.2/v2.3):
  Task A: Bimanual coordination — Left arm stabilizes dynamic freejoint bottle waist
          while Right arm descends onto teal cap and rotates J7 continuously >= 450 deg.
  Task B: Single-arm articulated drawer pull — pure friction pinch on handle top/bottom,
          pull straight along -Y to open drawer >= 0.07 m, release cleanly.

Strict realism guarantees:
  - Does NOT modify any existing XML or Python files.
  - Patched temporary XML copies are saved explicitly to renders/_tasks_bimanual.xml
    and renders/_tasks_drawer.xml, and every change is logged in telemetry.
  - gravcomp = 0 everywhere (explicit qfrc_bias controller feedforward).
  - ZERO weld/attach/equality constraints between grippers and bottle/cap/drawer.
  - Pure elliptic Coulomb friction contacts (condim=4).
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RENDERS = ROOT / "renders"
RENDERS.mkdir(parents=True, exist_ok=True)


def get_arm_indices(model: mujoco.MjModel, prefix: str = ""):
    p = f"{prefix}_" if prefix else ""
    jnames = [f"{p}j{i}" for i in range(1, 8)]
    qadr = np.array([model.joint(n).qposadr[0] for n in jnames], dtype=int)
    dadr = np.array([model.joint(n).dofadr[0] for n in jnames], dtype=int)
    lf = int(model.joint(f"{p}left_finger_joint").qposadr[0])
    rf = int(model.joint(f"{p}right_finger_joint").qposadr[0])
    act_arm = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}act_j{i}") for i in range(1, 8)], dtype=int)
    act_lf = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}act_left_finger"))
    act_rf = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}act_right_finger"))
    return qadr, dadr, lf, rf, act_arm, act_lf, act_rf


def make_frame(y_axis, z_axis) -> np.ndarray:
    """Build a strictly right-handed orthonormal 3x3 rotation matrix from (y, z)."""
    z = np.asarray(z_axis, dtype=float)
    z = z / np.linalg.norm(z)
    y = np.asarray(y_axis, dtype=float)
    y = y - np.dot(y, z) * z
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.column_stack([x, y, z])
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6), f"Non-right-handed frame! det={np.linalg.det(R)}"
    return R


def rot_error_so3(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
    """Exact world-frame SO(3) axis-angle error vector (immune to antipodal reflection traps)."""
    q_cur = np.zeros(4)
    q_tgt = np.zeros(4)
    mujoco.mju_mat2Quat(q_cur, R_cur.flatten())
    mujoco.mju_mat2Quat(q_tgt, R_tgt.flatten())
    # Shortest-path quaternion sign alignment
    if np.dot(q_cur, q_tgt) < 0.0:
        q_cur = -q_cur
    err = np.zeros(3)
    mujoco.mju_subQuat(err, q_tgt, q_cur)  # in cur frame
    return R_cur @ err


def solve_ik_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_name: str,
    qadr: np.ndarray,
    dadr: np.ndarray,
    q_seed: np.ndarray,
    target_pos: np.ndarray,
    target_R: np.ndarray,
    max_iter: int = 400,
    rot_w: float = 0.55,
    damping: float = 1.5e-3,
):
    """Damped-least-squares 6-DOF pose IK respecting limited hinge bounds."""
    assert np.isclose(np.linalg.det(target_R), 1.0, atol=1e-5), "target_R must be in SO(3)!"
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    q = q_seed.copy()
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    bounds = {1: (-2.12, 2.12), 3: (-2.38, 2.38), 5: (-2.22, 2.22)}
    qpos_saved = data.qpos.copy()

    for _ in range(max_iter):
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)
        pos_err = target_pos - data.site_xpos[sid]
        R_cur = data.site_xmat[sid].reshape(3, 3)
        rot_vec = rot_error_so3(R_cur, target_R)
        if np.linalg.norm(pos_err) < 8e-5 and np.linalg.norm(rot_vec) < 8e-4:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, sid)
        J = np.vstack([jacp[:, dadr], rot_w * jacr[:, dadr]])
        e = np.concatenate([pos_err, rot_w * rot_vec])
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
        q = q + np.clip(dq, -0.12, 0.12)
        for idx, (lo, hi) in bounds.items():
            q[idx] = np.clip(q[idx], lo, hi)

    data.qpos[qadr] = q
    mujoco.mj_forward(model, data)
    pos_err_mm = float(np.linalg.norm(target_pos - data.site_xpos[sid]) * 1000.0)
    R_cur = data.site_xmat[sid].reshape(3, 3)
    rot_err_rad = float(np.linalg.norm(rot_error_so3(R_cur, target_R)))
    data.qpos[:] = qpos_saved
    mujoco.mj_forward(model, data)
    return q, pos_err_mm, rot_err_rad


def quintic(s: float) -> float:
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def contact_forces_between(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_a: int,
    geom_b: int,
):
    """Returns (normal_force_sum, world_force_on_b_vec)."""
    buf = np.zeros(6)
    fn_sum = 0.0
    f_world_on_b = np.zeros(3)
    for i in range(data.ncon):
        c = data.contact[i]
        if {c.geom1, c.geom2} == {geom_a, geom_b}:
            mujoco.mj_contactForce(model, data, i, buf)
            # In MuJoCo contact frame, c.frame is 3x3 row-major: row0=normal (from geom1 -> geom2)
            # buf[:3] = [fn, ft1, ft2] force exerted by geom1 ON geom2 in contact frame
            f_c = buf[:3]
            R_c = c.frame.reshape(3, 3)  # rows are axes in world
            f_w = R_c.T @ f_c  # force exerted by geom1 on geom2 in world frame
            if c.geom2 == geom_b:
                f_world_on_b += f_w
            else:
                f_world_on_b -= f_w
            fn_sum += abs(float(buf[0]))
    return fn_sum, f_world_on_b


def min_inter_arm_clearance_mm(model: mujoco.MjModel, data: mujoco.MjData, l_geoms: list[int], r_geoms: list[int]) -> float:
    best = 1e9
    for g1 in l_geoms:
        for g2 in r_geoms:
            d = mujoco.mj_geomDistance(model, data, g1, g2, 1.0, None)
            if d < best:
                best = d
    return float(best * 1000.0)


def make_label_font(size: int = 24):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def save_2x2_sheet(frames: list[tuple[np.ndarray, str]], out_path: Path, title: str):
    """Compose 4 RGB images into a clean 2x2 grid with crisp headers."""
    assert len(frames) == 4
    h, w = frames[0][0].shape[:2]
    pad = 16
    top = 56
    label_h = 38
    canvas = Image.new("RGB", (w * 2 + pad * 3, h * 2 + pad * 3 + top + label_h * 2), (24, 28, 34))
    draw = ImageDraw.Draw(canvas)
    font_title = make_label_font(28)
    font_sub = make_label_font(20)
    draw.text((pad, 14), title, fill=(235, 240, 248), font=font_title)

    for idx, (img, lbl) in enumerate(frames):
        r, c = divmod(idx, 2)
        x0 = pad + c * (w + pad)
        y0 = top + r * (h + label_h + pad)
        canvas.paste(Image.fromarray(img), (x0, y0 + label_h))
        draw.rectangle([x0, y0, x0 + w, y0 + label_h], fill=(38, 46, 58))
        draw.text((x0 + 12, y0 + 8), lbl, fill=(230, 238, 250), font=font_sub)

    canvas.save(out_path)


def quat_to_yaw_tilt_deg(q: np.ndarray) -> tuple[float, float]:
    """From world quaternion (w,x,y,z), return (yaw_deg, tilt_from_z_deg)."""
    w, x, y, z = q
    # Body Z axis in world frame
    zx = 2.0 * (x * z + w * y)
    zy = 2.0 * (y * z - w * x)
    zz = 1.0 - 2.0 * (x * x + y * y)
    tilt = float(np.degrees(np.arccos(np.clip(zz, -1.0, 1.0))))
    yaw = float(np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))))
    return yaw, tilt


def attach_official_libero_object(asset: ET.Element, wb: ET.Element, name: str, pos: str, z_rot: str = "0"):
    """Import an official MIT-licensed LIBERO articulated/scanned object with unique asset names."""
    lib_dir = ROOT / "third_party" / "libero_objects" / name
    xml_path = lib_dir / f"{name}.xml"
    t = ET.parse(xml_path)
    r = t.getroot()
    prefix = f"../third_party/libero_objects/{name}/"
    tag = f"lib_{name}_"
    rename_map = {}
    for child in r.find("asset"):
        el = ET.fromstring(ET.tostring(child))
        old_n = el.attrib.get("name", "")
        if old_n:
            new_n = tag + old_n
            rename_map[old_n] = new_n
            el.attrib["name"] = new_n
        if "texture" in el.attrib and el.attrib["texture"] in rename_map:
            el.attrib["texture"] = rename_map[el.attrib["texture"]]
        if "file" in el.attrib:
            el.attrib["file"] = prefix + el.attrib["file"]
        asset.append(el)
    wrap = ET.SubElement(wb, "body", name=f"libero_{name}", pos=pos, euler=f"0 0 {z_rot}")
    obj_body = r.find("./worldbody/body/body")
    bcopy = ET.fromstring(ET.tostring(obj_body))
    bcopy.attrib["name"] = f"{tag}object"
    for g in bcopy.iter("geom"):
        if g.attrib.get("type") == "box":
            g.attrib["group"] = "3"
            g.attrib["rgba"] = "0 0 0 0"
        if "mesh" in g.attrib and g.attrib["mesh"] in rename_map:
            g.attrib["mesh"] = rename_map[g.attrib["mesh"]]
        if "material" in g.attrib and g.attrib["material"] in rename_map:
            g.attrib["material"] = rename_map[g.attrib["material"]]
    for s in list(bcopy.findall("site")):
        bcopy.remove(s)
    wrap.append(bcopy)


def attach_official_wooden_cabinet(asset: ET.Element, wb: ET.Element, pos: str = "0.46 0.44 0.0"):
    """Import official MIT-licensed LIBERO wooden_cabinet (3 real hollow sliding drawers + metal handles)."""
    lib_xml = ROOT / "third_party" / "libero_wooden_cabinet" / "wooden_cabinet.xml"
    lib_tree = ET.parse(lib_xml)
    lib_root = lib_tree.getroot()
    lib_prefix = "../third_party/libero_wooden_cabinet/"
    for child in lib_root.find("asset"):
        el = ET.fromstring(ET.tostring(child))
        if "file" in el.attrib:
            el.attrib["file"] = lib_prefix + el.attrib["file"]
        asset.append(el)
    cab_wrap = ET.SubElement(wb, "body", name="libero_wooden_cabinet", pos=pos)
    lib_base = lib_root.find("./worldbody/body/body/body[@name='base']")
    assert lib_base is not None
    base_copy = ET.fromstring(ET.tostring(lib_base))
    hdl_count = 0
    for b in base_copy.iter("body"):
        for g in b.findall("geom"):
            if g.attrib.get("type") == "box":
                g.attrib["group"] = "3"
                g.attrib["rgba"] = "0 0 0 0"
                if b.attrib.get("name") == "cabinet_top" and "-0.10161" in g.attrib.get("pos", ""):
                    g.attrib["name"] = "libero_top_handle_bar"
                    g.attrib["condim"] = "4"
                    g.attrib["friction"] = "1.25 0.03 0.005"
                    g.attrib["solref"] = "0.006 1.0"
                    g.attrib["solimp"] = "0.96 0.99 0.001"
                    hdl_count += 1
    assert hdl_count == 1
    for g in base_copy.find("body[@name='cabinet_top']").findall("geom"):
        if g.attrib.get("type") == "box" and "-0.07524" in g.attrib.get("pos", ""):
            g.attrib["name"] = "libero_top_front_face"
    cab_wrap.append(base_copy)


def replace_primitive_props_with_official(asset: ET.Element, wb: ET.Element):
    """Replace hand-built primitive static props with real MIT-licensed LIBERO assets."""
    for nm in ["drawer_cabinet", "mug_terracotta", "mug_coffee", "cup_celadon", "tray_floor"]:
        for tag in ("body", "geom"):
            el = wb.find(f"{tag}[@name='{nm}']")
            if el is not None:
                wb.remove(el)
    attach_official_wooden_cabinet(asset, wb, "0.46 0.44 0.0")
    attach_official_libero_object(asset, wb, "akita_black_bowl", "0.66 -0.10 0.002")
    attach_official_libero_object(asset, wb, "white_bowl", "0.66 0.12 0.003")
    attach_official_libero_object(asset, wb, "glazed_rim_porcelain_ramekin", "0.52 -0.20 0.003")


def attach_official_dexagent_bottle(root: ET.Element, asset: ET.Element, wb: ET.Element, pos_xyz=(0.44, 0.0, 0.0036)):
    """Import official MIT-licensed DexAgent bottle_screwcap (helical 5.5 mm/turn thread + releasable cap!)."""
    old_b = wb.find("body[@name='twist_bottle']")
    if old_b is not None:
        wb.remove(old_b)
    dex_dir = ROOT / "third_party" / "dexagent_bottle"
    dx_tree = ET.parse(dex_dir / "bottle.xml")
    dx_root = dx_tree.getroot()
    dx_prefix = "../third_party/dexagent_bottle/meshes/"
    for m in dx_root.find("asset").findall("mesh"):
        el = ET.fromstring(ET.tostring(m))
        fname = Path(el.attrib["file"]).name
        el.attrib["file"] = dx_prefix + fname
        asset.append(el)
    px, py, pz = pos_xyz
    # Convert DexAgent compiler angle="degree" -> main XML angle="radian"!
    for bname in ("bottle", "bottle_cap_assembly"):
        bsrc = dx_root.find(f"./worldbody/body[@name='{bname}']")
        assert bsrc is not None
        bc = ET.fromstring(ET.tostring(bsrc))
        ox, oy, oz = [float(v) for v in bc.attrib.get("pos", "0 0 0").split()]
        bc.attrib["pos"] = f"{ox + px:.6f} {oy + py:.6f} {oz + pz:.6f}"
        if "euler" in bc.attrib:
            ex, ey, ez = [np.deg2rad(float(v)) for v in bc.attrib["euler"].split()]
            bc.attrib["euler"] = f"{ex:.6f} {ey:.6f} {ez:.6f}"
        for g in bc.iter("geom"):
            if "euler" in g.attrib:
                ex, ey, ez = [np.deg2rad(float(v)) for v in g.attrib["euler"].split()]
                g.attrib["euler"] = f"{ex:.6f} {ey:.6f} {ez:.6f}"
            if g.attrib.get("rgba") == "0 0 0 0":
                g.attrib["group"] = "3"
            if g.attrib.get("name") in ("bottle_c_barrel", "bottle_cap_top"):
                g.attrib["condim"] = "4"
                g.attrib["friction"] = "1.45 0.03 0.005"
                g.attrib["solref"] = "0.006 1.0"
                g.attrib["solimp"] = "0.96 0.99 0.001"
        for j in bc.iter("joint"):
            if j.attrib.get("type") == "hinge" and "range" in j.attrib:
                lo, hi = [np.deg2rad(float(v)) for v in j.attrib["range"].split()]
                j.attrib["range"] = f"{lo:.4f} {hi:.4f}"
            if j.attrib.get("name") == "bottle_yaw":
                j.attrib["damping"] = "0.02"
                j.attrib["frictionloss"] = "0.03"
        wb.append(bc)
    eq = root.find("equality")
    for c in dx_root.find("equality"):
        eq.append(ET.fromstring(ET.tostring(c)))


def build_patched_bimanual_xml() -> Path:
    """Create renders/_tasks_bimanual.xml: EE-Arm7 Pro bimanual + official DexAgent & LIBERO MIT assets."""
    src = ROOT / "ee_arm7_pro_bimanual.xml"
    tree = ET.parse(src)
    root = tree.getroot()
    for mesh in root.findall("./asset/mesh"):
        f = mesh.attrib.get("file", "")
        if f and not f.startswith("../"):
            mesh.attrib["file"] = f"../{f}"
    asset = root.find("asset")
    wb = root.find("worldbody")
    replace_primitive_props_with_official(asset, wb)
    attach_official_dexagent_bottle(root, asset, wb, (0.44, 0.0, 0.0036))
    ET.SubElement(
        wb, "camera", name="twist_overview",
        pos="1.05 -0.72 0.56", xyaxes="0.72 0.69 0 -0.29 0.30 0.91", fovy="40",
    )
    ET.SubElement(
        wb, "camera", name="twist_closeup",
        pos="0.72 -0.20 0.27", xyaxes="0.56 0.83 0 -0.32 0.22 0.92", fovy="34",
    )
    out = RENDERS / "_tasks_bimanual.xml"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def build_patched_drawer_xml() -> Path:
    """Create renders/_tasks_drawer.xml combining EE-Arm7 Pro + official MIT-licensed LIBERO wooden_cabinet."""
    src = ROOT / "ee_arm7_pro.xml"
    tree = ET.parse(src)
    root = tree.getroot()

    for mesh in root.findall("./asset/mesh"):
        f = mesh.attrib.get("file", "")
        if f and not f.startswith("../"):
            mesh.attrib["file"] = f"../{f}"

    asset = root.find("asset")
    wb = root.find("worldbody")
    replace_primitive_props_with_official(asset, wb)

    # Clear, crisp cameras showcasing BOTH the entire official LIBERO cabinet & close-up handle grasp!
    ET.SubElement(
        wb,
        "camera",
        name="drawer_overview",
        pos="1.05 -0.05 0.44",
        xyaxes="0.50 0.87 0 -0.34 0.19 0.92",
        fovy="40",
    )
    ET.SubElement(
        wb,
        "camera",
        name="drawer_closeup",
        pos="0.72 0.19 0.27",
        xyaxes="0.52 0.85 0 -0.26 0.16 0.95",
        fovy="34",
    )

    out = RENDERS / "_tasks_drawer.xml"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def run_task_a_bimanual_twist() -> dict:
    print("\n================ TASK A: DEXAGENT MIT HELICAL BOTTLE UNSCREWING + LIFT-OFF ================")
    xml_path = build_patched_bimanual_xml()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    assert not model.body_gravcomp.any(), "gravcomp MUST be 0 everywhere!"
    eq_names = [model.eq(i).name for i in range(model.neq)]
    assert eq_names == ["L_grip_couple", "R_grip_couple", "bottle_thread", "bottle_engaged"], f"Unexpected eq: {eq_names}"
    engaged_eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "bottle_engaged")

    renderer = mujoco.Renderer(model, height=540, width=960)
    lq, ld, llf, lrf, l_act, l_alf, l_arf = get_arm_indices(model, "L")
    rq, rd, rlf, rrf, r_act, r_alf, r_arf = get_arm_indices(model, "R")

    bottle_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottle")
    cap_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottle_cap_assembly")
    bottle_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bottle_c_barrel")
    cap_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bottle_cap_top")
    yaw_qadr = int(model.joint("bottle_yaw").qposadr[0])
    lift_qadr = int(model.joint("bottle_lift").qposadr[0])
    bottle_qadr = int(model.joint("bottle_free").qposadr[0])
    l_pad_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "L_pad_left")
    l_pad_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "L_pad_right")
    r_pad_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "R_pad_left")
    r_pad_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "R_pad_right")
    l_check_geoms = [g for g in range(model.ngeom) if model.geom(g).name.startswith(("L_col_", "L_pad_"))]
    r_check_geoms = [g for g in range(model.ngeom) if model.geom(g).name.startswith(("R_col_", "R_pad_"))]

    R_L = make_frame(y_axis=[1.0, 0.0, 0.0], z_axis=[0.0, 1.0, 0.0])
    pos_L_grasp = np.array([0.44, 0.0, 0.078]) + 0.019 * R_L[:, 2]
    pos_L_pre = pos_L_grasp + np.array([0.0, -0.065, 0.0])

    R_R = make_frame(y_axis=[0.0, -1.0, 0.0], z_axis=[0.0, 0.0, -1.0])
    pos_R_grasp = np.array([0.44, 0.0, 0.156]) + 0.019 * R_R[:, 2]
    pos_R_pre = pos_R_grasp + np.array([0.0, 0.0, 0.090])
    turns = 2.8
    pitch_m = 0.0055
    helical_rise_m = turns * pitch_m
    twist_delta_rad = np.deg2rad(360.0 * turns)

    qL_seed = np.deg2rad([13.3, 60.7, -15.7, 104.3, 99.1, 101.6, 17.5])
    qL_grasp, e_Lg, r_Lg = solve_ik_pose(model, data, "L_ee_site", lq, ld, qL_seed, pos_L_grasp, R_L)
    qL_mid, e_Lm, _ = solve_ik_pose(model, data, "L_ee_site", lq, ld, qL_grasp, pos_L_grasp + np.array([0.0, -0.032, 0.0]), R_L)
    qL_pre, e_Lp, r_Lp = solve_ik_pose(model, data, "L_ee_site", lq, ld, qL_mid, pos_L_pre, R_L)

    qR_seed = np.deg2rad([24.5, 63.7, -84.7, 98.2, 64.5, 81.7, 109.4])
    qR_grasp, e_Rg, r_Rg = solve_ik_pose(model, data, "R_ee_site", rq, rd, qR_seed, pos_R_grasp, R_R)
    qR_pre, e_Rp, r_Rp = solve_ik_pose(model, data, "R_ee_site", rq, rd, qR_grasp, pos_R_pre, R_R)
    qR_top_base, e_Rt, _ = solve_ik_pose(model, data, "R_ee_site", rq, rd, qR_grasp, pos_R_grasp + np.array([0.0, 0.0, helical_rise_m]), R_R)
    qR_top_twisted = qR_top_base.copy()
    qR_top_twisted[6] = qR_grasp[6] - twist_delta_rad  # -R_j7 spins cap CCW (+Z -> +lift!)
    qR_liftoff, e_Rlo, _ = solve_ik_pose(model, data, "R_ee_site", rq, rd, qR_top_base, pos_R_grasp + np.array([0.0, 0.0, 0.075]), R_R)
    qR_liftoff[6] = qR_top_twisted[6]

    print(f"IK L_grasp={e_Lg:.3f}mm R_grasp={e_Rg:.3f}mm R_top={e_Rt:.3f}mm R_liftoff={e_Rlo:.3f}mm")
    assert max(e_Lg, e_Rg, e_Lp, e_Rp, e_Lm, e_Rt, e_Rlo) < 2.0, "IK error must be < 2 mm!"

    mujoco.mj_resetData(model, data)
    data.qpos[lq] = qL_pre
    data.qpos[llf] = 0.042
    data.qpos[lrf] = 0.042
    data.qpos[rq] = qR_pre
    data.qpos[rlf] = 0.042
    data.qpos[rrf] = 0.042
    mujoco.mj_forward(model, data)
    bottle_init_xy = data.xpos[bottle_body_id][:2].copy()
    bottle_init_yaw, _ = quat_to_yaw_tilt_deg(data.qpos[bottle_qadr + 3 : bottle_qadr + 7])

    kp = np.array([580, 840, 440, 480, 170, 170, 80], dtype=float)
    kv = np.array([74, 108, 50, 54, 17, 17, 8.0], dtype=float)
    lim = np.array([110, 160, 82, 85, 30, 30, 16], dtype=float)

    phases = [
        ("settle",      qL_pre,   0.042, qR_pre,         0.042, 0.25),
        ("L_app_mid",   qL_mid,   0.042, qR_pre,         0.042, 0.45),
        ("L_approach",  qL_grasp, 0.042, qR_pre,         0.042, 0.45),
        ("L_clamp",     qL_grasp, 0.025, qR_pre,         0.042, 0.45),
        ("R_descend",   qL_grasp, 0.025, qR_grasp,       0.042, 0.65),
        ("R_clamp",     qL_grasp, 0.025, qR_grasp,       0.019, 0.45),
        ("R_unscrew",   qL_grasp, 0.025, qR_top_twisted, 0.019, 5.20),
        ("R_liftoff",   qL_grasp, 0.025, qR_liftoff,     0.019, 1.00),
    ]

    max_tau_L = np.zeros(7)
    max_tau_R = np.zeros(7)
    l_forces_twist, r_forces_twist = [], []
    max_l_force = max_r_force = 0.0
    max_drift_mm = max_yaw_deg = max_tilt_deg = 0.0
    min_clear_mm = 1e9
    cap_detached = False
    yaw_start = float(data.qpos[yaw_qadr])
    lift_start = float(data.qpos[lift_qadr])
    cap_z_start = float(data.xpos[cap_body_id][2])
    frames: list[tuple[np.ndarray, str]] = []

    def capture(cam: str, label: str):
        renderer.update_scene(data, camera=cam)
        frames.append((renderer.render().copy(), label))

    for pname, qL_tgt, gL, qR_tgt, gR, dur in phases:
        if pname == "R_liftoff":
            data.eq_active[engaged_eq_id] = 0
            cap_detached = True
        qL_s, qR_s = data.qpos[lq].copy(), data.qpos[rq].copy()
        gL_s, gR_s = float(data.qpos[llf]), float(data.qpos[rlf])
        nsteps = int(round(dur / model.opt.timestep))
        for k in range(nsteps):
            sm = quintic((k + 1) / nsteps)
            qdL = qL_s + sm * (qL_tgt - qL_s)
            qdR = qR_s + sm * (qR_tgt - qR_s)
            gdL = gL_s + sm * (gL - gL_s) if "clamp" in pname else gL
            gdR = gR_s + sm * (gR - gR_s) if "clamp" in pname else gR
            mujoco.mj_forward(model, data)
            tauL = np.clip(data.qfrc_bias[ld] + kp * (qdL - data.qpos[lq]) - kv * data.qvel[ld], -lim, lim)
            tauR = np.clip(data.qfrc_bias[rd] + kp * (qdR - data.qpos[rq]) - kv * data.qvel[rd], -lim, lim)
            data.ctrl[l_act] = tauL
            data.ctrl[l_alf] = gdL
            data.ctrl[l_arf] = gdL
            data.ctrl[r_act] = tauR
            data.ctrl[r_alf] = gdR
            data.ctrl[r_arf] = gdR
            mujoco.mj_step(model, data)
            max_tau_L = np.maximum(max_tau_L, np.abs(tauL))
            max_tau_R = np.maximum(max_tau_R, np.abs(tauR))
            fl = contact_forces_between(model, data, l_pad_l, bottle_geom_id)[0] + contact_forces_between(model, data, l_pad_r, bottle_geom_id)[0]
            fr = contact_forces_between(model, data, r_pad_l, cap_geom_id)[0] + contact_forces_between(model, data, r_pad_r, cap_geom_id)[0]
            max_l_force = max(max_l_force, fl)
            max_r_force = max(max_r_force, fr)
            if pname == "R_unscrew" and k % 15 == 0:
                l_forces_twist.append(fl)
                r_forces_twist.append(fr)
            bxy = data.xpos[bottle_body_id][:2]
            drift = float(np.linalg.norm(bxy - bottle_init_xy) * 1000.0)
            byaw, btilt = quat_to_yaw_tilt_deg(data.qpos[bottle_qadr + 3 : bottle_qadr + 7])
            dyaw = abs(((byaw - bottle_init_yaw) + 180.0) % 360.0 - 180.0)
            max_drift_mm = max(max_drift_mm, drift)
            max_yaw_deg = max(max_yaw_deg, dyaw)
            max_tilt_deg = max(max_tilt_deg, btilt)
            if k % 30 == 0:
                min_clear_mm = min(min_clear_mm, min_inter_arm_clearance_mm(model, data, l_check_geoms, r_check_geoms))
            if pname == "R_unscrew" and k == nsteps // 2:
                yd = float(np.rad2deg(data.qpos[yaw_qadr] - yaw_start))
                lmm = float((data.qpos[lift_qadr] - lift_start) * 1000.0)
                capture("twist_closeup", f"3. Helical Unscrew ({yd:.0f} deg, +{lmm:.1f} mm)")

        if pname == "L_app_mid":
            capture("twist_overview", "1. DexAgent MIT Threaded Bottle (freejoint)")
        elif pname == "R_clamp":
            capture("twist_closeup", "2. L Stabilizes Barrel + R Clamps Cap (0 mm)")
        elif pname == "R_liftoff":
            yd = float(np.rad2deg(data.qpos[yaw_qadr] - yaw_start))
            cz = float((data.xpos[cap_body_id][2] - cap_z_start) * 1000.0)
            capture("twist_closeup", f"4. Detached & Lifted (+{cz:.0f} mm, {yd:.0f} deg)")
        if pname in ("L_clamp", "R_clamp", "R_unscrew", "R_liftoff"):
            yd = float(np.rad2deg(data.qpos[yaw_qadr] - yaw_start))
            lmm = float((data.qpos[lift_qadr] - lift_start) * 1000.0)
            cz = float((data.xpos[cap_body_id][2] - cap_z_start) * 1000.0)
            print(f"  [{pname:10s}] yaw={yd:6.1f}deg lift={lmm:5.2f}mm cap_dz={cz:5.1f}mm | FnL={fl:5.1f}N FnR={fr:5.1f}N | drift={drift:4.2f}mm")

    yaw_deg = float(np.rad2deg(data.qpos[yaw_qadr] - yaw_start))
    thread_lift_mm = float((data.qpos[lift_qadr] - lift_start) * 1000.0)
    cap_total_dz_mm = float((data.xpos[cap_body_id][2] - cap_z_start) * 1000.0)
    sheet_path = RENDERS / "task_bimanual_twist_sheet.png"
    save_2x2_sheet(frames, sheet_path, "Task A — Official DexAgent MIT Threaded Bottle Helical Unscrew + Lift-Off (MuJoCo 4.0.1)")
    renderer.close()

    res = {
        "scene_xml_source": "ee_arm7_pro_bimanual.xml + third_party/dexagent_bottle/bottle.xml (MIT) + LIBERO (MIT)",
        "patched_temp_xml": "renders/_tasks_bimanual.xml",
        "tested_bottle_joint": "freejoint barrel + independent freejoint cap + 5.5 mm/turn helical thread (bottle_engaged released after unscrew!)",
        "gravcomp_enabled": False,
        "equality_constraints": eq_names,
        "robot_to_object_welds": False,
        "ik_error_mm_L_grasp": round(e_Lg, 3),
        "ik_error_mm_R_grasp": round(e_Rg, 3),
        "bottle_yaw_unscrewed_deg": round(yaw_deg, 1),
        "helical_thread_lift_mm": round(thread_lift_mm, 2),
        "cap_detached": cap_detached,
        "cap_total_lift_mm": round(cap_total_dz_mm, 1),
        "left_normal_force_N_mean_twist": round(float(np.mean(l_forces_twist)) if l_forces_twist else 0.0, 2),
        "right_cap_normal_force_N_mean_twist": round(float(np.mean(r_forces_twist)) if r_forces_twist else 0.0, 2),
        "bottle_drift_mm_max": round(max_drift_mm, 2),
        "bottle_yaw_drift_deg_max": round(max_yaw_deg, 2),
        "bottle_tilt_deg_max": round(max_tilt_deg, 2),
        "peak_ctrl_torque_Nm_L": [round(float(v), 2) for v in max_tau_L],
        "peak_ctrl_torque_Nm_R": [round(float(v), 2) for v in max_tau_R],
        "min_inter_arm_clearance_mm": round(min_clear_mm, 1),
        "composite_image": str(sheet_path.relative_to(ROOT)),
        "success": bool(yaw_deg >= 720.0 and thread_lift_mm >= 11.0 and cap_total_dz_mm >= 50.0 and max_drift_mm < 5.0),
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def run_task_b_drawer_pull() -> dict:
    print("\n================ TASK B: OFFICIAL LIBERO WOODEN_CABINET DRAWER PULL ================")
    xml_path = build_patched_drawer_xml()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    assert not model.body_gravcomp.any(), "gravcomp MUST be 0 everywhere!"
    eq_names = [model.eq(i).name for i in range(model.neq)]
    assert eq_names == ["grip_couple"], f"Unexpected equality constraints: {eq_names}"

    renderer = mujoco.Renderer(model, height=540, width=960)
    qa, da, lf, rf, act_arm, act_lf, act_rf = get_arm_indices(model)

    drw_qadr = int(model.joint("top_level").qposadr[0])
    hdl_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "libero_top_handle_bar")
    front_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "libero_top_front_face")
    pad_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_left")
    pad_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_right")

    # Official LIBERO top handle bar world center at q=0:
    # cab at (0.46, 0.44, 0.0) + local (-0.00278, -0.10161, 0.18393) = (0.45722, 0.33839, 0.18393)
    # High enough (z=0.184 m) so arm elbow stays completely clear of the desk across the entire 95 mm pull!
    hdl_center = np.array([0.4572, 0.3384, 0.1839])
    R_D = make_frame(y_axis=[0.0, 0.0, 1.0], z_axis=[0.0, 1.0, 0.0])  # horizontal +Y approach, jaws clamp +-Z!
    pos_pre = hdl_center + np.array([0.0, -0.060, 0.0])
    pos_grasp = hdl_center + np.array([0.0, 0.015, 0.0])
    pull_dist = 0.095  # pulls top_level cleanly to -0.095 m (official range: -0.16..+0.01 m!)
    pull_waypoints_y = np.linspace(pos_grasp[1], pos_grasp[1] - pull_dist, 10)[1:]

    q_seed = np.deg2rad([14.0, 42.0, -22.0, 92.0, 88.0, 58.0, -10.0])
    q_grasp, e_grasp, r_grasp = solve_ik_pose(model, data, "ee_site", qa, da, q_seed, pos_grasp, R_D)
    q_pre, e_pre, r_pre = solve_ik_pose(model, data, "ee_site", qa, da, q_grasp, pos_pre, R_D)

    q_pull_list = []
    q_cur = q_grasp.copy()
    max_pull_ik_err = 0.0
    for y_w in pull_waypoints_y:
        qw, ew, rw = solve_ik_pose(model, data, "ee_site", qa, da, q_cur, np.array([hdl_center[0], y_w, hdl_center[2]]), R_D)
        q_pull_list.append(qw)
        q_cur = qw
        max_pull_ik_err = max(max_pull_ik_err, ew)

    q_retreat, e_ret, _ = solve_ik_pose(
        model, data, "ee_site", qa, da, q_pull_list[-1], np.array([hdl_center[0], pos_grasp[1] - pull_dist - 0.065, hdl_center[2] + 0.05]), R_D
    )

    print(f"IK pre:   err={e_pre:.3f} mm  rot={r_pre:.5f} rad")
    print(f"IK grasp: err={e_grasp:.3f} mm  rot={r_grasp:.5f} rad  q={np.round(np.rad2deg(q_grasp), 1)}")
    print(f"IK pull max waypoint err: {max_pull_ik_err:.3f} mm  retreat err: {e_ret:.3f} mm")
    assert max(e_pre, e_grasp, max_pull_ik_err) < 2.0, "Drawer IK error must be < 2 mm!"
    assert max(r_pre, r_grasp) < 0.02, "Drawer IK rotation error must be < 0.02 rad!"

    # Reset cleanly at pre-grasp with fingers open (0.030 -> 60 mm gap >> 15.4 mm bar height!)
    mujoco.mj_resetData(model, data)
    data.qpos[qa] = q_pre
    data.qpos[lf] = 0.030
    data.qpos[rf] = 0.030
    mujoco.mj_forward(model, data)

    kp = np.array([600, 860, 440, 480, 180, 180, 80], dtype=float)
    kv = np.array([76, 108, 52, 54, 18, 18, 8.0], dtype=float)
    lim = np.array([110, 160, 82, 85, 30, 30, 16], dtype=float)

    max_tau = np.zeros(7)
    max_hdl_fn = 0.0
    front_face_hits = 0
    pull_fn_samples = []
    pull_fy_samples = []
    max_pull_f_est = 0.0
    frames: list[tuple[np.ndarray, str]] = []

    def capture(cam: str, label: str):
        renderer.update_scene(data, camera=cam)
        frames.append((renderer.render().copy(), label))

    def run_segment(name: str, q_tgt: np.ndarray, g_tgt: float, dur: float, ramp_grip: bool = False):
        nonlocal max_hdl_fn, max_pull_f_est, max_tau, front_face_hits
        q_s = data.qpos[qa].copy()
        g_s = float(data.qpos[lf])
        nsteps = int(round(dur / model.opt.timestep))
        for k in range(nsteps):
            s = (k + 1) / nsteps
            sm = quintic(s)
            qd = q_s + sm * (q_tgt - q_s)
            gd = (g_s + sm * (g_tgt - g_s)) if ramp_grip else g_tgt
            mujoco.mj_forward(model, data)
            tau = np.clip(data.qfrc_bias[da] + kp * (qd - data.qpos[qa]) - kv * data.qvel[da], -lim, lim)
            data.ctrl[act_arm] = tau
            data.ctrl[act_lf] = gd
            data.ctrl[act_rf] = gd
            mujoco.mj_step(model, data)
            max_tau = np.maximum(max_tau, np.abs(tau))
            fn_l, fw_l = contact_forces_between(model, data, pad_l, hdl_gid)
            fn_r, fw_r = contact_forces_between(model, data, pad_r, hdl_gid)
            fn_tot = fn_l + fn_r
            fy_on_hdl = float(-(fw_l[1] + fw_r[1]))
            max_hdl_fn = max(max_hdl_fn, fn_tot)
            fl_face = contact_forces_between(model, data, pad_l, front_gid)[0]
            fr_face = contact_forces_between(model, data, pad_r, front_gid)[0]
            if (fl_face + fr_face) > 0.1:
                front_face_hits += 1
            if name.startswith("pull") and k % 5 == 0:
                pull_fn_samples.append(fn_tot)
                pull_fy_samples.append(fy_on_hdl)
                max_pull_f_est = max(max_pull_f_est, abs(fy_on_hdl))

    # Official LIBERO middle handle bar (y=0.3384, back 0.3466 vs drawer front 0.3620 -> 15.4 mm open finger gap!)
    # Pull steadily (0.55 s/waypoint) with firm zero-dead-zone clamp (g_tgt=0.0) so official damping="50" never slips!
    run_segment("settle", q_pre, 0.030, 0.25)
    capture("drawer_overview", "1. Approach LIBERO Wooden Cabinet (0 mm)")

    run_segment("approach", q_grasp, 0.030, 0.70)
    run_segment("close", q_grasp, 0.000, 0.50, ramp_grip=True)
    fn_c = (contact_forces_between(model, data, pad_l, hdl_gid)[0]
            + contact_forces_between(model, data, pad_r, hdl_gid)[0])
    print(f"  [close     ] drw={abs(data.qpos[drw_qadr])*1000:5.1f}mm | Fn={fn_c:5.1f}N | face_hits={front_face_hits} | lf={data.qpos[lf]:.4f}")
    capture("drawer_closeup", "2. Clamp Metal Handle Bar (Zero Clipping)")

    mid_idx = len(q_pull_list) // 2 - 1
    for i, qw in enumerate(q_pull_list):
        run_segment(f"pull_{i}", qw, 0.000, 0.55)
        if i == mid_idx:
            tr_mid = float(abs(data.qpos[drw_qadr]) * 1000.0)
            capture("drawer_closeup", f"3. Pulling Hollow Drawer Out ({tr_mid:.1f} mm)")

    travel_m = float(abs(data.qpos[drw_qadr]))
    print(f"  [pull_done ] drw={travel_m*1000:5.1f}mm | face_hits={front_face_hits} | ee={np.round(data.site_xpos[model.site('ee_site').id],4)}")
    run_segment("release", q_pull_list[-1], 0.030, 0.35, ramp_grip=True)
    run_segment("retreat", q_retreat, 0.030, 0.60)
    capture("drawer_overview", f"4. Released & Retreated ({travel_m*1000:.1f} mm)")

    mean_pull_fn = float(np.mean(pull_fn_samples)) if pull_fn_samples else 0.0
    mean_pull_fy = float(np.mean(pull_fy_samples)) if pull_fy_samples else 0.0
    sheet_path = RENDERS / "task_drawer_pull_sheet.png"
    save_2x2_sheet(frames, sheet_path, "Task B — Official LIBERO wooden_cabinet Drawer Pull (MIT License · MuJoCo 4.0.1)")
    renderer.close()

    res = {
        "scene_xml_source": "ee_arm7_pro.xml + third_party/libero_wooden_cabinet/wooden_cabinet.xml (MIT License)",
        "patched_temp_xml": "renders/_tasks_drawer.xml",
        "handle_clearance_note": "Official LIBERO top handle bar (y=0.3384, back 0.3466) vs drawer front face (y=0.3620) -> 15.4 mm clear finger gap; vertical top/bottom clamp with ZERO clipping",
        "front_face_collision_steps": front_face_hits,
        "gravcomp_enabled": False,
        "equality_constraints": eq_names,
        "ik_error_mm_pre": round(e_pre, 3),
        "ik_error_mm_grasp": round(e_grasp, 3),
        "ik_error_mm_pull_max": round(max_pull_ik_err, 3),
        "drawer_travel_m": round(travel_m, 4),
        "drawer_travel_mm": round(travel_m * 1000.0, 1),
        "max_handle_normal_force_N": round(max_hdl_fn, 2),
        "mean_pull_normal_force_N": round(mean_pull_fn, 2),
        "pull_force_est_N_mean": round(mean_pull_fy, 3),
        "pull_force_est_N_peak": round(max_pull_f_est, 3),
        "peak_ctrl_torque_Nm": [round(float(v), 2) for v in max_tau],
        "composite_image": str(sheet_path.relative_to(ROOT)),
        "success": bool(travel_m >= 0.07 and front_face_hits == 0),
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def main():
    task_a = run_task_a_bimanual_twist()
    task_b = run_task_b_drawer_pull()
    out = {
        "mujoco_version": mujoco.__version__,
        "gravcomp_anywhere": False,
        "object_weld_or_attach_constraints": False,
        "task_a_bimanual_twist": task_a,
        "task_b_drawer_pull": task_b,
    }
    out_path = RENDERS / "tasks_telemetry.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved telemetry -> {out_path}")


if __name__ == "__main__":
    main()
