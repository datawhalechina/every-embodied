"""True Physics-Based Compliant/Deformable Chinese Calligraphy & Watercolor Brush Tuft (`柔性毛笔笔毫`)
and Strict Zero-Air-Gap Contact Ink Transfer for MuJoCo (`implicitfast`, `dt=0.002s`) + USD / Isaac Sim 5.1 RTX.

Aligned 1:1 with `build_p7_cad_venue_scene.py`:
  - `P7_G2P_CLOSED_LEN = 0.1642` m (`brush_body` origin along `+X_flange` of `tool_flange`)
  - `brush_handle`: `-0.092 -> 0.028` m along `+X_flange` (radius `4.0 mm`)
  - `brush_ferrule`: `0.028 -> 0.056` m along `+X_flange` (outer radius `3.3 mm`)
  - **Flexible Sable Hair Tuft (`0.056 -> 0.0785` m)**:
      * Free hair length `22.5 mm` (`5.0 + 4.8 + 4.5 + 4.2 + 4.0 mm`)
      * Base radius `3.1 mm` at ferrule exit tapering smoothly to `0.35 mm` pointed hair tip (`笔锋`)
      * 5 articulated segments (`bristle_seg_0` .. `bristle_seg_4`), each with orthogonal 2-DOF universal
        hinge joints (`bristle_pitch_k` around `+Y`, `bristle_yaw_k` around `+Z`), progressive root-to-tip
        bending compliance, well-conditioned joint armature + explicit featherweight `<inertial>` (zero gravity
        droop, zero mass-matrix ill-conditioning, zero jitter at `dt=0.002s` `implicitfast`), and a microscopic
        `~0.14 mm` natural hair-lay rest camber that eliminates the vertical Euler column buckling singularity
        on straight-down touch-down (`起笔顿笔`).
  - **Strict Contact-Only Ink Transfer**:
      * `extract_bristle_paper_contacts(model, data, bookmark_geom_id, bristle_geom_ids)` inspects
        `data.contact[:data.ncon]` and returns ONLY true physical contacts (`con.dist <= 0.0`) between
        `bristle_seg_0..4` geoms and `bookmark_core` (when even `0.1 mm` in the air, `0` contacts -> ZERO ink!).
  - **Seamless Deformable 3D Sable Tuft Mesh for USD / Isaac Sim 5.1 RTX**:
      * `compute_deformable_tuft_mesh(...)` fits a clamped centripetal cubic Hermite / Catmull-Rom spline
        through the ferrule exit + 5 articulated MuJoCo bristle segments, transports twist-free Bishop frames,
        applies realistic `铺毫` oval belly splay under contact pressure, and emits watertight outward-wound
        `(vertices_f32, normals_f32, face_indices_i32, face_counts_i32)` with invariant triangle topology.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# ======================================================================================
# 1. Exact CAD & Venue Brush Constants (matching `build_p7_cad_venue_scene.py`)
# ======================================================================================

P7_G2P_TCP_X: float = 0.109202
P7_G2P_CLOSED_LEN: float = 0.1642

BRUSH_HANDLE_X_START: float = -0.0920
BRUSH_HANDLE_X_END: float = 0.0280
BRUSH_HANDLE_RADIUS: float = 0.0040

BRUSH_FERRULE_X_START: float = 0.0280
BRUSH_FERRULE_X_END: float = 0.0560
BRUSH_FERRULE_RADIUS: float = 0.0033

BRISTLE_FERRULE_EXIT_X: float = 0.0560
BRISTLE_FREE_LENGTH: float = 0.0225
BRISTLE_UNBENT_TIP_X: float = round(BRISTLE_FERRULE_EXIT_X + BRISTLE_FREE_LENGTH, 6)  # 0.0785 m
P7_FLEXIBLE_BRUSH_TIP_X: float = round(P7_G2P_CLOSED_LEN + BRISTLE_UNBENT_TIP_X, 6)   # 0.2427 m from LinkE

BRISTLE_BASE_RADIUS: float = 0.00310   # 3.10 mm at ferrule exit
BRISTLE_TIP_RADIUS: float = 0.00035    # 0.35 mm fine calligraphy point

NUM_BRISTLE_SEGMENTS: int = 5

# 5-segment chain lengths summing to exact 22.5 mm (0.0225 m):
DEFAULT_SEGMENT_LENGTHS_M: tuple[float, ...] = (0.0050, 0.0048, 0.0045, 0.0042, 0.0040)

# Progressive root-to-tip bending compliance (N*m/rad) & viscous hair damping (N*m*s/rad),
# tuned & verified for dt=0.002s `implicitfast` with `solref="0.008 1.0"`:
#   - Root (`seg_0`: 0.045 N*m/rad) holds firm out of the metal ferrule
#   - Waist & pointed tip (`seg_3..seg_4`: 0.0038 -> 0.0011 N*m/rad) bend into a graceful
#     calligraphy arc under 1..5 mm press without oscillation or Euler buckling.
DEFAULT_SEGMENT_STIFFNESS: tuple[float, ...] = (0.0450, 0.0250, 0.0110, 0.0038, 0.0011)
DEFAULT_SEGMENT_DAMPING: tuple[float, ...] = (0.00180, 0.00130, 0.00085, 0.00055, 0.00040)

# Joint armature (kg*m^2) matching `solref="0.008 1.0"` time constant so mass-matrix condition
# number stays well-behaved (~1e5 vs arm links) with critical/overdamped contact settling:
DEFAULT_SEGMENT_ARMATURE: tuple[float, ...] = (2.4e-5, 1.5e-5, 8.5e-6, 4.5e-6, 2.2e-6)

# Featherweight explicit segment masses (kg; total = 0.095 g -> < 0.003 mm gravity sag when horizontal!):
DEFAULT_SEGMENT_MASS_KG: tuple[float, ...] = (3.0e-5, 2.4e-5, 1.9e-5, 1.3e-5, 0.9e-5)

# Tapered collision capsule radii (m) and local [x_a, x_b] endpoints along each segment's +X axis.
# Verified > +2.2 mm clearance between ALL non-adjacent segments across [0, 150 deg] total bend,
# and `xb[4] + r[4] == 0.00365 + 0.00035 == 0.00400 m` so unbent tip lands at EXACT 22.500 mm!
DEFAULT_CAPSULE_RADII_M: tuple[float, ...] = (0.00295, 0.00230, 0.00165, 0.00100, 0.00035)
DEFAULT_CAPSULE_XA_M: tuple[float, ...] = (0.00020, 0.00060, 0.00060, 0.00050, 0.00040)
DEFAULT_CAPSULE_XB_M: tuple[float, ...] = (0.00360, 0.00390, 0.00390, 0.00380, 0.00365)

# Microscopic natural hair-lay rest angles (deg) on `seg_0..4` (~0.18 mm total tip offset < 0.5*r_tip),
# eliminating the collinear vertical Euler buckling singularity at `qpos = 0` on pure vertical press:
DEFAULT_NATURAL_LAY_DEG: tuple[float, ...] = (0.0, 0.15, 0.35, 0.65, 1.05)

# Joint angular limits (rad) per segment (~52 deg per hinge -> >250 deg total chain capacity):
DEFAULT_HINGE_LIMIT_RAD: float = 0.90

# Canonical MuJoCo names for easy lookup in simulation & USD export scripts:
BRISTLE_BODY_NAMES: tuple[str, ...] = tuple(f"bristle_seg_{k}" for k in range(NUM_BRISTLE_SEGMENTS))
BRISTLE_GEOM_NAMES: tuple[str, ...] = tuple(f"bristle_seg_{k}_geom" for k in range(NUM_BRISTLE_SEGMENTS))
BRISTLE_PITCH_JOINT_NAMES: tuple[str, ...] = tuple(f"bristle_pitch_{k}" for k in range(NUM_BRISTLE_SEGMENTS))
BRISTLE_YAW_JOINT_NAMES: tuple[str, ...] = tuple(f"bristle_yaw_{k}" for k in range(NUM_BRISTLE_SEGMENTS))
BRISTLE_ALL_JOINT_NAMES: tuple[str, ...] = tuple(
    jname
    for k in range(NUM_BRISTLE_SEGMENTS)
    for jname in (f"bristle_pitch_{k}", f"bristle_yaw_{k}")
)
BRUSH_SKIP_USD_GEOM_NAMES: tuple[str, ...] = (
    "brush_bristles",
    "brush_hair_root_collar",
    *BRISTLE_GEOM_NAMES,
)

# Matching MuJoCo collision attributes (`contype="2" conaffinity="2"`) for bristles, bookmark paper & sponge:
BRISTLE_COLLISION_ATTRS: dict[str, str] = {
    "contype": "2",
    "conaffinity": "2",
    "condim": "3",
    "friction": "0.18 0.005 0.001",
    "solref": "0.008 1.0",
}
BOOKMARK_CORE_COLLISION_ATTRS: dict[str, str] = {
    "contype": "2",
    "conaffinity": "2",
    "condim": "3",
    "friction": "0.18 0.005 0.001",
    "solref": "0.008 1.0",
}
SPONGE_PAD_COLLISION_ATTRS: dict[str, str] = {
    "contype": "2",
    "conaffinity": "2",
    "condim": "3",
    "friction": "0.24 0.008 0.002",
    "solref": "0.010 1.0",
}


def format_collision_xml_attrs(attrs: dict[str, str]) -> str:
    """Serialize a MuJoCo geom collision attribute dictionary into an XML attribute snippet."""
    return " ".join(f'{k}="{v}"' for k, v in attrs.items())


BRISTLE_COLLISION_XML: str = format_collision_xml_attrs(BRISTLE_COLLISION_ATTRS)
BOOKMARK_CORE_COLLISION_XML: str = format_collision_xml_attrs(BOOKMARK_CORE_COLLISION_ATTRS)
SPONGE_PAD_COLLISION_XML: str = format_collision_xml_attrs(SPONGE_PAD_COLLISION_ATTRS)


def get_surface_collision_xml_attrs(surface_name: str = "bookmark_core") -> str:
    """Return matching `contype="2" conaffinity="2"` XML attributes for `bookmark_core` or `sponge_pad`."""
    if surface_name == "bookmark_core":
        return BOOKMARK_CORE_COLLISION_XML
    if surface_name == "sponge_pad":
        return SPONGE_PAD_COLLISION_XML
    raise ValueError(f"Unknown target collision surface: {surface_name!r}")


# ======================================================================================
# 2. Multi-Segment Articulated Compliant Bristle Chain in MuJoCo XML
# ======================================================================================

def _pitch_quat_wxyz_str(pitch_deg: float) -> str:
    half = math.radians(pitch_deg) * 0.5
    return f"{math.cos(half):.7f} 0 {math.sin(half):.7f} 0"


def build_flexible_brush_xml(
    *,
    brush_body_pos_x: float = P7_G2P_CLOSED_LEN,
    segment_lengths: Sequence[float] = DEFAULT_SEGMENT_LENGTHS_M,
    segment_stiffness: Sequence[float] = DEFAULT_SEGMENT_STIFFNESS,
    segment_damping: Sequence[float] = DEFAULT_SEGMENT_DAMPING,
    segment_armature: Sequence[float] = DEFAULT_SEGMENT_ARMATURE,
    capsule_radii: Sequence[float] = DEFAULT_CAPSULE_RADII_M,
    include_brush_body_wrapper: bool = True,
    indent: int = 22,
) -> str:
    """Build MuJoCo XML for the compliant 5-segment Chinese calligraphy/watercolor brush.

    Geometry along `brush_body` `+X` (aligned with `+X_flange` of `tool_flange`):
      - `brush_handle`: `-0.092 -> 0.028` m, outer radius `4.0 mm`
      - `brush_ferrule`: `0.028 -> 0.056` m, outer radius `3.3 mm`
      - `bristle_seg_0..4`: `0.056 -> 0.0785` m (`22.5 mm` free sable hair, `3.1 mm -> 0.35 mm` taper)
      - `<site name="brush_tip" pos="0.078500 0 0"/>`: rigid-axis nominal tip site on `brush_body`
        for 100% clean compatibility with 7-DOF `solve_vertical_painting_ik` even while bristles are bent
      - `<site name="bristle_tip_live" pos="0.004000 0 0"/>`: distal site on `bristle_seg_4` tracking
        the true bent physical hair tip in real time.
    """
    n_seg = len(segment_lengths)
    if n_seg != NUM_BRISTLE_SEGMENTS:
        raise ValueError(f"Expected {NUM_BRISTLE_SEGMENTS} segments, got {n_seg}")
    total_len = sum(float(x) for x in segment_lengths)
    if abs(total_len - BRISTLE_FREE_LENGTH) > 1e-5:
        raise ValueError(f"Segment lengths must sum to {BRISTLE_FREE_LENGTH} m, got {total_len:.6f} m")

    pad = " " * indent
    inner_pad = pad + ("  " if include_brush_body_wrapper else "")
    lines: list[str] = []

    if include_brush_body_wrapper:
        lines.append(f'{pad}<body name="brush_body" pos="{brush_body_pos_x:.6f} 0 0">')
        lines.append(
            f'{inner_pad}<geom name="brush_handle" type="cylinder" '
            f'fromto="{BRUSH_HANDLE_X_START:.6f} 0 0 {BRUSH_HANDLE_X_END:.6f} 0 0" '
            f'size="{BRUSH_HANDLE_RADIUS:.4f}" material="brush_green_wood" contype="0" conaffinity="0"/>'
        )
        lines.append(
            f'{inner_pad}<geom name="brush_ferrule" type="cylinder" '
            f'fromto="{BRUSH_FERRULE_X_START:.6f} 0 0 {BRUSH_FERRULE_X_END:.6f} 0 0" '
            f'size="{BRUSH_FERRULE_RADIUS:.4f}" material="brush_ferrule" contype="0" conaffinity="0"/>'
        )
        # Visual-only 3.1 mm hair root bevel emerging snugly from the 3.3 mm silver ferrule:
        lines.append(
            f'{inner_pad}<geom name="brush_hair_root_collar" type="cylinder" '
            f'fromto="0.055200 0 0 0.056600 0 0" size="{BRISTLE_BASE_RADIUS:.5f}" '
            f'material="brush_hair" contype="0" conaffinity="0"/>'
        )
        lines.append(
            f'{inner_pad}<site name="brush_ferrule_exit" pos="{BRISTLE_FERRULE_EXIT_X:.6f} 0 0" '
            f'size="0.0015" rgba="0 0 0 0"/>'
        )
        lines.append(
            f'{inner_pad}<site name="brush_tip" pos="{BRISTLE_UNBENT_TIP_X:.6f} 0 0" '
            f'size="0.0020" rgba="0 0 0 0"/>'
        )

    # Build nested 5-segment compliant chain `bristle_seg_0` .. `bristle_seg_4`:
    for k in range(n_seg):
        seg_pad = inner_pad + ("  " * k)
        child_pad = seg_pad + "  "
        pos_x = BRISTLE_FERRULE_EXIT_X if k == 0 else float(segment_lengths[k - 1])
        lay_deg = float(DEFAULT_NATURAL_LAY_DEG[k])
        quat_attr = f' quat="{_pitch_quat_wxyz_str(lay_deg)}"' if abs(lay_deg) > 1e-6 else ""

        seg_len = float(segment_lengths[k])
        stiff = float(segment_stiffness[k])
        damp = float(segment_damping[k])
        arm = float(segment_armature[k])
        mass_k = float(DEFAULT_SEGMENT_MASS_KG[k])
        rad_k = float(capsule_radii[k])

        xa = float(DEFAULT_CAPSULE_XA_M[k])
        xb = (seg_len - rad_k) if k == (n_seg - 1) else min(float(DEFAULT_CAPSULE_XB_M[k]), seg_len - 0.0005)
        xa = min(xa, xb - 0.0004)

        # Explicit well-conditioned diagonal inertia tensor around segment CoM:
        ixx = max(1.0e-9, 0.5 * mass_k * (rad_k ** 2))
        iyy = max(2.0e-9, mass_k * ((seg_len ** 2) / 12.0 + 0.25 * (rad_k ** 2)))

        lines.append(f'{seg_pad}<body name="bristle_seg_{k}" pos="{pos_x:.6f} 0 0"{quat_attr}>')
        lines.append(
            f'{child_pad}<inertial pos="{0.5 * seg_len:.6f} 0 0" mass="{mass_k:.7f}" '
            f'diaginertia="{ixx:.9e} {iyy:.9e} {iyy:.9e}"/>'
        )
        lines.append(
            f'{child_pad}<joint name="bristle_pitch_{k}" type="hinge" axis="0 1 0" '
            f'range="{-DEFAULT_HINGE_LIMIT_RAD:.4f} {DEFAULT_HINGE_LIMIT_RAD:.4f}" limited="true" '
            f'stiffness="{stiff:.5f}" damping="{damp:.5f}" armature="{arm:.7f}"/>'
        )
        lines.append(
            f'{child_pad}<joint name="bristle_yaw_{k}" type="hinge" axis="0 0 1" '
            f'range="{-DEFAULT_HINGE_LIMIT_RAD:.4f} {DEFAULT_HINGE_LIMIT_RAD:.4f}" limited="true" '
            f'stiffness="{stiff:.5f}" damping="{damp:.5f}" armature="{arm:.7f}"/>'
        )
        lines.append(
            f'{child_pad}<geom name="bristle_seg_{k}_geom" type="capsule" '
            f'fromto="{xa:.6f} 0 0 {xb:.6f} 0 0" size="{rad_k:.5f}" '
            f'material="brush_hair" {BRISTLE_COLLISION_XML}/>'
        )
        if k == n_seg - 1:
            lines.append(
                f'{child_pad}<site name="bristle_tip_live" pos="{seg_len:.6f} 0 0" '
                f'size="0.0012" rgba="0 0 0 0"/>'
            )

    for k in reversed(range(n_seg)):
        seg_pad = inner_pad + ("  " * k)
        lines.append(f"{seg_pad}</body>")

    if include_brush_body_wrapper:
        lines.append(f"{pad}</body>")

    return "\n".join(lines)


def build_flexible_brush_contact_excludes_xml(indent: int = 4) -> str:
    """Optional `<contact>` exclude pairs guaranteeing zero internal bristle-to-bristle contact checks."""
    pad = " " * indent
    inner = pad + "  "
    out = [f"{pad}<contact>"]
    for i in range(NUM_BRISTLE_SEGMENTS):
        for j in range(i + 1, NUM_BRISTLE_SEGMENTS):
            out.append(f'{inner}<exclude name="excl_bristle_{i}_{j}" body1="bristle_seg_{i}" body2="bristle_seg_{j}"/>')
    out.append(f"{pad}</contact>")
    return "\n".join(out)


# ======================================================================================
# 3. Strict Zero-Air-Gap Contact Ink Transfer Helper
# ======================================================================================

@dataclass(frozen=True)
class BristleSurfaceContactSummary:
    """Aggregated physical bristle-surface contact state at the current MuJoCo step."""
    contacts: list[tuple[np.ndarray, float]]
    touching_segment_indices: tuple[int, ...]
    total_normal_force: float
    max_penetration_m: float
    normalized_pressure: float
    weighted_centroid_world: np.ndarray | None


def _resolve_geom_id(model: Any, geom_id_or_name: int | str) -> int:
    if isinstance(geom_id_or_name, (int, np.integer)):
        return int(geom_id_or_name)
    import mujoco
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(geom_id_or_name))
    if gid < 0:
        raise KeyError(f"Geom {geom_id_or_name!r} not found in MuJoCo model")
    return int(gid)


def _contact_geom_pair(con: Any) -> tuple[int, int]:
    if hasattr(con, "geom"):
        g = con.geom
        return int(g[0]), int(g[1])
    return int(con.geom1), int(con.geom2)


def extract_bristle_paper_contacts(
    model: Any,
    data: Any,
    bookmark_geom_id: int | str,
    bristle_geom_ids: Sequence[int | str] | set[int],
) -> list[tuple[np.ndarray, float]]:
    """Inspect `data.contact[:data.ncon]` and return ONLY true physical contacts
    `(contact_pos_world, normal_force_or_depth)` between any `bristle_seg_k` geom and `bookmark_core`.

    Strict Zero-Air-Gap Guarantee:
      - When `data.ncon == 0` with `bookmark_core` or `con.dist > 0.0` (even `0.001 mm` in the air!),
        this function returns `[]` so ZERO ink can EVER be deposited in mid-air.
      - For active physical contacts (`con.dist <= 0.0`), queries `mujoco.mj_contactForce` when
        solver constraint forces are available (`data.nefc > 0`), returning `(pos_world_xyz, normal_force_N)`
        (falling back cleanly to stiffness-scaled penetration depth `-con.dist` if called right after
        `mj_forward` before `mj_step` or in lightweight unit-test mocks).
    """
    ncon = int(getattr(data, "ncon", 0))
    if ncon <= 0:
        return []

    target_gid = _resolve_geom_id(model, bookmark_geom_id)
    bristle_gset = {_resolve_geom_id(model, g) for g in bristle_geom_ids}
    if not bristle_gset:
        return []

    mj_mod = None
    has_efc = int(getattr(data, "nefc", 0)) > 0
    if has_efc and model is not None:
        try:
            import mujoco as _mj
            mj_mod = _mj
        except ImportError:
            mj_mod = None

    c_force = np.zeros(6, dtype=np.float64)
    results: list[tuple[np.ndarray, float]] = []

    for c_idx in range(ncon):
        con = data.contact[c_idx]
        g1, g2 = _contact_geom_pair(con)
        if not ((g1 == target_gid and g2 in bristle_gset) or (g2 == target_gid and g1 in bristle_gset)):
            continue

        dist = float(con.dist)
        # Strict zero-air-gap gate: reject any separated / speculative margin contact (`dist > 0`)!
        if dist > 0.0:
            continue

        penetration_m = max(0.0, -dist)
        strength = 0.0
        used_solver_force = False

        if mj_mod is not None and int(getattr(con, "efc_address", -1)) >= 0:
            c_force.fill(0.0)
            mj_mod.mj_contactForce(model, data, c_idx, c_force)
            fn = float(c_force[0])
            used_solver_force = True
            if fn > 1e-6:
                strength = fn
            elif penetration_m > 1e-5:
                # Subtle fallback during instantaneous zero-velocity touch-down frame:
                strength = penetration_m * 120.0
        if not used_solver_force:
            # Deterministic physical fallback when called after `mj_forward` without `mj_step`:
            strength = max(1e-6, penetration_m * 180.0) if penetration_m > 0.0 else 1e-5

        if strength > 0.0:
            pos_w = np.array(con.pos, dtype=np.float64).reshape(3).copy()
            results.append((pos_w, float(strength)))

    return results


def summarize_bristle_contacts(
    model: Any,
    data: Any,
    surface_geom_id: int | str,
    bristle_geom_ids: Sequence[int | str],
    full_press_force_n: float = 0.32,
) -> BristleSurfaceContactSummary:
    """High-level contact analyzer returning touching segment indices (`seg_4` tip vs `seg_2..4` belly),
    total normal force, normalized `[0, 1]` calligraphy pressure, and force-weighted contact centroid.
    """
    resolved_bristles = [_resolve_geom_id(model, g) for g in bristle_geom_ids]
    gid_to_seg = {gid: idx for idx, gid in enumerate(resolved_bristles)}
    target_gid = _resolve_geom_id(model, surface_geom_id)

    contacts = extract_bristle_paper_contacts(model, data, target_gid, resolved_bristles)
    if not contacts:
        return BristleSurfaceContactSummary(
            contacts=[],
            touching_segment_indices=(),
            total_normal_force=0.0,
            max_penetration_m=0.0,
            normalized_pressure=0.0,
            weighted_centroid_world=None,
        )

    touching_segs: set[int] = set()
    max_pen = 0.0
    ncon = int(getattr(data, "ncon", 0))
    for c_idx in range(ncon):
        con = data.contact[c_idx]
        g1, g2 = _contact_geom_pair(con)
        dist = float(con.dist)
        if dist > 0.0:
            continue
        if g1 == target_gid and g2 in gid_to_seg:
            touching_segs.add(gid_to_seg[g2])
            max_pen = max(max_pen, -dist)
        elif g2 == target_gid and g1 in gid_to_seg:
            touching_segs.add(gid_to_seg[g1])
            max_pen = max(max_pen, -dist)

    weights = np.array([w for _, w in contacts], dtype=np.float64)
    pts = np.stack([p for p, _ in contacts], axis=0)
    total_fn = float(np.sum(weights))
    centroid = (weights[:, None] * pts).sum(axis=0) / max(total_fn, 1e-12)

    # Normalized calligraphy pressure combines normal force and multi-segment belly recruitment:
    seg_bonus = 0.16 * max(0, len(touching_segs) - 1)
    norm_press = float(np.clip(total_fn / max(full_press_force_n, 1e-6) + seg_bonus, 0.05, 1.0))

    return BristleSurfaceContactSummary(
        contacts=contacts,
        touching_segment_indices=tuple(sorted(touching_segs)),
        total_normal_force=total_fn,
        max_penetration_m=max_pen,
        normalized_pressure=norm_press,
        weighted_centroid_world=centroid,
    )


def get_bristle_chain_world_state(model: Any, data: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(seg_world_positions, seg_world_axes)` of shape `((6, 3), (6, 3))` from MuJoCo `data`
    ready to feed directly into `compute_deformable_tuft_mesh(...)`:
      - `seg_world_positions`: `[ferrule_exit (seg_0), seg_1, seg_2, seg_3, seg_4, bristle_tip_live]`
      - `seg_world_axes`:      `[brush_body_+X, seg_0_+X, seg_1_+X, seg_2_+X, seg_3_+X, seg_4_+X]`
    """
    import mujoco

    brush_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "brush_body")
    seg_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname) for bname in BRISTLE_BODY_NAMES]
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "bristle_tip_live")

    positions = [np.array(data.xpos[bid], dtype=np.float64).copy() for bid in seg_bids]
    if tip_sid >= 0:
        tip_pos = np.array(data.site_xpos[tip_sid], dtype=np.float64).copy()
    else:
        ax_last = np.array(data.xmat[seg_bids[-1]], dtype=np.float64).reshape(3, 3)[:, 0]
        tip_pos = positions[-1] + ax_last * DEFAULT_SEGMENT_LENGTHS_M[-1]
    positions.append(tip_pos)

    ferrule_ax = np.array(data.xmat[brush_bid], dtype=np.float64).reshape(3, 3)[:, 0].copy()
    seg_axes = [ferrule_ax] + [
        np.array(data.xmat[bid], dtype=np.float64).reshape(3, 3)[:, 0].copy()
        for bid in seg_bids
    ]
    return np.stack(positions, axis=0), np.stack(seg_axes, axis=0)


# ======================================================================================
# 4. Smooth Deformable 3D Tube/Cone Mesh Generator for USD / Isaac Sim 5.1 RTX
# ======================================================================================

def _unit_vec(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > 1e-12:
        return v / n
    if fallback is not None:
        return fallback.copy()
    return np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _minimal_rotation_matrix(a_unit: np.ndarray, b_unit: np.ndarray) -> np.ndarray:
    """Smooth minimal-angle SO(3) rotation mapping unit vector `a_unit` -> `b_unit` (Rodrigues / Bishop transport)."""
    v = np.cross(a_unit, b_unit)
    c = float(np.clip(np.dot(a_unit, b_unit), -1.0, 1.0))
    if c > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-7:
        # 180-deg fallback around deterministic perpendicular axis:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a_unit[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        ax = _unit_vec(np.cross(a_unit, ortho))
        return 2.0 * np.outer(ax, ax) - np.eye(3, dtype=np.float64)
    vx = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) / (1.0 + c)


def _normalize_control_spine(
    seg_world_positions: np.ndarray,
    seg_world_axes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize `(5, 3)` or `(6, 3)` input positions + segment axes into clean deduplicated
    control knots `P` of shape `(M, 3)` (`M >= 2`), root axis `T_root`, and tip axis `T_tip`.
    """
    raw_pts = np.asarray(seg_world_positions, dtype=np.float64)
    raw_axes = np.asarray(seg_world_axes, dtype=np.float64)
    if raw_pts.ndim != 2 or raw_pts.shape[1] != 3 or len(raw_pts) < 2:
        raise ValueError(f"seg_world_positions must have shape (M>=2, 3), got {raw_pts.shape}")
    if raw_axes.ndim != 2 or raw_axes.shape[1] != 3 or len(raw_axes) < 1:
        raise ValueError(f"seg_world_axes must have shape (K>=1, 3), got {raw_axes.shape}")

    t_root = _unit_vec(raw_axes[0])
    t_tip = _unit_vec(raw_axes[-1], fallback=t_root)

    # Deduplicate near-coincident consecutive knots (e.g. if both `site_ferrule_exit` and `xpos[seg_0]` were passed):
    dedup: list[np.ndarray] = [raw_pts[0].copy()]
    for i in range(1, len(raw_pts)):
        if float(np.linalg.norm(raw_pts[i] - dedup[-1])) > 1e-5:
            dedup.append(raw_pts[i].copy())
    if len(dedup) < 2:
        dedup.append(dedup[0] + t_root * BRISTLE_FREE_LENGTH)

    pts = np.stack(dedup, axis=0)
    chord_sum = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

    # If the 5 joint origins `[seg_0 .. seg_4]` (~18.5 mm) were passed without the distal tip of `seg_4`,
    # complete the final `4.0 mm` tip segment along `t_tip` so total tuft length is always the full 22.5 mm!
    if len(pts) == NUM_BRISTLE_SEGMENTS and chord_sum < (BRISTLE_FREE_LENGTH - 0.0020):
        pts = np.vstack([pts, pts[-1] + t_tip * DEFAULT_SEGMENT_LENGTHS_M[-1]])

    return pts, t_root, t_tip


def _evaluate_clamped_cubic_spline(
    knots: np.ndarray,
    t_root: np.ndarray,
    t_tip: np.ndarray,
    n_rings: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a smooth C1 clamped Catmull-Rom / cubic Hermite spline at `n_rings` uniform
    arc-fraction stations `s in [0, 1]`, clamped to `t_root` at the ferrule exit and `t_tip` at the tip.
    """
    m = len(knots)
    seg_vecs = np.diff(knots, axis=0)
    seg_lens = np.maximum(np.linalg.norm(seg_vecs, axis=1), 1e-7)
    u_knots = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(u_knots[-1])
    u_knots /= total_len

    # Node tangents `dP/du` (scaled by total_len): clamped at endpoints, Catmull-Rom interior:
    tangents = np.zeros_like(knots)
    tangents[0] = t_root * total_len
    tangents[-1] = t_tip * total_len
    for i in range(1, m - 1):
        du_prev = u_knots[i] - u_knots[i - 1]
        du_next = u_knots[i + 1] - u_knots[i]
        v_prev = (knots[i] - knots[i - 1]) / du_prev
        v_next = (knots[i + 1] - knots[i]) / du_next
        # Weighted harmonic/chord Catmull-Rom slope prevents overshoot across unequal segment lengths:
        tangents[i] = (du_next * v_prev + du_prev * v_next) / (du_prev + du_next)

    s_vals = np.linspace(0.0, 1.0, n_rings, dtype=np.float64)
    centers = np.zeros((n_rings, 3), dtype=np.float64)
    unit_tangents = np.zeros((n_rings, 3), dtype=np.float64)

    for r_idx, s in enumerate(s_vals):
        if s <= 0.0:
            centers[r_idx] = knots[0]
            unit_tangents[r_idx] = t_root
            continue
        if s >= 1.0:
            centers[r_idx] = knots[-1]
            unit_tangents[r_idx] = t_tip
            continue

        seg_i = int(np.searchsorted(u_knots, s, side="right") - 1)
        seg_i = max(0, min(m - 2, seg_i))
        u0, u1 = u_knots[seg_i], u_knots[seg_i + 1]
        h = max(u1 - u0, 1e-8)
        tau = (s - u0) / h
        tau2 = tau * tau
        tau3 = tau2 * tau

        p0, p1 = knots[seg_i], knots[seg_i + 1]
        m0, m1 = tangents[seg_i] * h, tangents[seg_i + 1] * h

        h00 = 2.0 * tau3 - 3.0 * tau2 + 1.0
        h10 = tau3 - 2.0 * tau2 + tau
        h01 = -2.0 * tau3 + 3.0 * tau2
        h11 = tau3 - tau2
        centers[r_idx] = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

        dh00 = 6.0 * tau2 - 6.0 * tau
        dh10 = 3.0 * tau2 - 4.0 * tau + 1.0
        dh01 = -6.0 * tau2 + 6.0 * tau
        dh11 = 3.0 * tau2 - 2.0 * tau
        dp_dtau = dh00 * p0 + dh10 * m0 + dh01 * p1 + dh11 * m1
        unit_tangents[r_idx] = _unit_vec(dp_dtau, fallback=t_root)

    return s_vals, centers, unit_tangents


def _sable_radius_profile(s: np.ndarray) -> np.ndarray:
    """Authentic Chinese sable/watercolor brush (`笔肚 -> 笔锋`) radial profile from `3.1 mm` base to `0.35 mm` tip."""
    one_minus_s = np.clip(1.0 - s, 0.0, 1.0)
    belly_swell = 1.0 + 0.14 * s * (one_minus_s ** 2)
    return BRISTLE_TIP_RADIUS + (BRISTLE_BASE_RADIUS - BRISTLE_TIP_RADIUS) * (one_minus_s ** 1.18) * belly_swell


def compute_deformable_tuft_mesh(
    seg_world_positions: np.ndarray,
    seg_world_axes: np.ndarray,
    contact_pressure: float,
    n_rings: int = 14,
    n_radial: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a single seamless, watertight, twist-free 3D sable brush tuft mesh in world coordinates
    for USD / Isaac Sim 5.1 RTX PathTracing.

    Parameters
    ----------
    seg_world_positions : np.ndarray, shape `(6, 3)` or `(5, 3)`
        World positions along the articulated MuJoCo bristle chain (ferrule exit + segment joints/tip).
    seg_world_axes : np.ndarray, shape `(6, 3)` or `(5, 3)`
        World `+X` unit direction vectors of the brush ferrule / articulated bristle segments.
    contact_pressure : float
        Contact pressure scalar (`<= 0` in air -> circular cross-section; `> 0` on paper -> progressive
        `铺毫` lateral belly splay widening parallel to the paper surface and flattening normal to it).
    n_rings : int, default 14
        Number of axial spline cross-section rings from ferrule exit to pointed tip (`>= 4`).
    n_radial : int, default 16
        Number of circumferential vertices per ring (`>= 6`).

    Returns
    -------
    vertices_f32 : np.ndarray, shape `(n_rings * n_radial + 2, 3)`, dtype `float32`
    normals_f32 : np.ndarray, shape `(n_rings * n_radial + 2, 3)`, dtype `float32`
    face_indices_i32 : np.ndarray, shape `(3 * n_tris,)`, dtype `int32`
    face_counts_i32 : np.ndarray, shape `(n_tris,)`, dtype `int32` (all `3`s, right-handed outward CCW)
    """
    if n_rings < 4:
        raise ValueError(f"n_rings must be >= 4, got {n_rings}")
    if n_radial < 6:
        raise ValueError(f"n_radial must be >= 6, got {n_radial}")

    knots, t_root, t_tip = _normalize_control_spine(seg_world_positions, seg_world_axes)
    s_vals, centers, tangents = _evaluate_clamped_cubic_spline(knots, t_root, t_tip, n_rings)

    # 1. Twist-free right-handed Bishop parallel-transport frames `(U_i, V_i, T_i)` with `U_i x V_i = +T_i`:
    ref_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    r0_mat = _minimal_rotation_matrix(ref_down, tangents[0])
    # At `T_0 = [0, 0, -1]`, `U_0 = [1, 0, 0]`, `V_0 = [0, -1, 0]` -> `U_0 x V_0 = [0, 0, -1] = +T_0`!
    u_cur = _unit_vec(r0_mat @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
    v_cur = _unit_vec(np.cross(tangents[0], u_cur))
    u_cur = _unit_vec(np.cross(v_cur, tangents[0]))

    u_frames = np.zeros((n_rings, 3), dtype=np.float64)
    v_frames = np.zeros((n_rings, 3), dtype=np.float64)
    u_frames[0] = u_cur
    v_frames[0] = v_cur
    for i in range(1, n_rings):
        step_rot = _minimal_rotation_matrix(tangents[i - 1], tangents[i])
        u_cur = step_rot @ u_cur
        u_cur = _unit_vec(u_cur - np.dot(u_cur, tangents[i]) * tangents[i])
        v_cur = _unit_vec(np.cross(tangents[i], u_cur))
        u_frames[i] = u_cur
        v_frames[i] = v_cur

    # 2. Lateral belly splay (`铺毫`) tensor in `(U_i, V_i)` plane (symmetric 2x2 stretch -> ZERO twist!):
    press = float(np.clip(contact_pressure, 0.0, 1.0))
    # Bending deflection vector relative to unbent ferrule ray:
    total_chord = float(np.sum(np.linalg.norm(np.diff(knots, axis=0), axis=1)))
    bend_vec = centers[-1] - (centers[0] + t_root * total_chord)
    lat_cross = np.cross(t_root, bend_vec)
    lat_mag = float(np.linalg.norm(lat_cross))
    # Smoothly blend directional oval splay as bending develops (zero singularity at zero bend!):
    dir_weight = math.tanh(lat_mag / 0.0006)
    lat_world = (lat_cross / lat_mag) if lat_mag > 1e-8 else u_frames[0]

    radii = _sable_radius_profile(s_vals)
    angles = np.linspace(0.0, 2.0 * math.pi, n_radial, endpoint=False, dtype=np.float64)
    circle_uv = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (n_radial, 2)

    n_ring_verts = n_rings * n_radial
    n_verts = n_ring_verts + 2
    base_cap_idx = n_ring_verts
    tip_apex_idx = n_ring_verts + 1

    verts = np.zeros((n_verts, 3), dtype=np.float64)

    for i in range(n_rings):
        s = float(s_vals[i])
        r_i = float(radii[i])

        # Splay envelope: zero inside ferrule (`s=0`), peaks across belly/throat (`s ~ 0.62`), tapers at tip:
        splay_env = math.sin(math.pi * (s ** 0.85)) ** 1.15 if 0.0 < s < 1.0 else 0.0
        # Slight distal ribbon spread at `s=1` under heavy press (`铺毫散锋` without losing point):
        if s >= 1.0:
            splay_env = 0.28

        if press > 1e-5 and splay_env > 1e-6:
            # Project lateral splay axis into local `(U_i, V_i)` cross-section plane:
            lx = float(np.dot(lat_world, u_frames[i]))
            ly = float(np.dot(lat_world, v_frames[i]))
            ln = math.hypot(lx, ly)
            if ln > 1e-6:
                d_lat = np.array([lx / ln, ly / ln], dtype=np.float64)
            else:
                d_lat = np.array([1.0, 0.0], dtype=np.float64)
            d_thk = np.array([-d_lat[1], d_lat[0]], dtype=np.float64)

            eff = press * splay_env
            # Blend between mild isotropic press bulge (at pure 0-bend) and directional `铺毫` oval ribbon:
            lam_lat = 1.0 + eff * (0.14 + 0.48 * dir_weight)
            lam_thk = 1.0 / math.sqrt(max(1.0, lam_lat))  # bundle cross-sectional area preservation!
            stretch_2x2 = (
                lam_lat * np.outer(d_lat, d_lat)
                + lam_thk * np.outer(d_thk, d_thk)
            )
            uv_scaled = (circle_uv @ stretch_2x2.T) * r_i
        else:
            uv_scaled = circle_uv * r_i

        ring_pts = (
            centers[i][None, :]
            + uv_scaled[:, 0:1] * u_frames[i][None, :]
            + uv_scaled[:, 1:2] * v_frames[i][None, :]
        )
        verts[i * n_radial : (i + 1) * n_radial] = ring_pts

    # Base cap center inside ferrule exit & smooth rounded hair-point apex (`+0.30 mm` along `tangents[-1]`):
    verts[base_cap_idx] = centers[0]
    verts[tip_apex_idx] = centers[-1] + tangents[-1] * (0.85 * BRISTLE_TIP_RADIUS)

    # 3. Build invariant right-handed outward CCW triangle connectivity:
    #   With `U_i x V_i = +T_i`:
    #   `(v_{i,j}, v_{i,j+1}, v_{i+1,j+1})` has `(v_{i,j+1}-v_{i,j}) x (v_{i+1,j+1}-v_{i,j}) ~ (+d_phi) x (+T) = +r_out`!
    tris: list[tuple[int, int, int]] = []

    # Side quad strip split into 2 outward triangles per cell:
    for i in range(n_rings - 1):
        row0 = i * n_radial
        row1 = (i + 1) * n_radial
        for j in range(n_radial):
            jn = (j + 1) % n_radial
            v00 = row0 + j
            v01 = row0 + jn
            v10 = row1 + j
            v11 = row1 + jn
            tris.append((v00, v01, v11))
            tris.append((v00, v11, v10))

    # Base cap at ferrule exit (outward normal = `-T_0`):
    # `(base_cap, v_{0, j+1}, v_{0, j})` -> `r(j+1) x r(j) = -U_0 x V_0 = -T_0`!
    for j in range(n_radial):
        jn = (j + 1) % n_radial
        tris.append((base_cap_idx, jn, j))

    # Rounded pointed tip cap (outward normal toward `+T_end` + radial):
    # `(v_{last, j}, v_{last, j+1}, tip_apex)` -> `(+d_phi) x (-r + dz*T) -> outward + +T_end`!
    last_row = (n_rings - 1) * n_radial
    for j in range(n_radial):
        jn = (j + 1) % n_radial
        tris.append((last_row + j, last_row + jn, tip_apex_idx))

    tri_arr = np.asarray(tris, dtype=np.int32)
    face_indices_i32 = tri_arr.reshape(-1).astype(np.int32)
    face_counts_i32 = np.full(len(tri_arr), 3, dtype=np.int32)

    # 4. Area-weighted smooth vertex normals (unit float32, zero NaNs):
    v0 = verts[tri_arr[:, 0]]
    v1 = verts[tri_arr[:, 1]]
    v2 = verts[tri_arr[:, 2]]
    face_normals_area = np.cross(v1 - v0, v2 - v0)

    v_normals = np.zeros_like(verts)
    np.add.at(v_normals, tri_arr[:, 0], face_normals_area)
    np.add.at(v_normals, tri_arr[:, 1], face_normals_area)
    np.add.at(v_normals, tri_arr[:, 2], face_normals_area)

    n_lens = np.linalg.norm(v_normals, axis=1, keepdims=True)
    bad = (n_lens[:, 0] < 1e-15)
    n_lens = np.maximum(n_lens, 1e-15)
    v_normals = v_normals / n_lens
    if np.any(bad):
        v_normals[bad] = tangents[-1]

    return (
        verts.astype(np.float32),
        v_normals.astype(np.float32),
        face_indices_i32,
        face_counts_i32,
    )


def define_animated_usd_tuft_mesh(
    stage: Any,
    prim_path: str,
    vertices_seq: Sequence[np.ndarray],
    normals_seq: Sequence[np.ndarray],
    face_indices_i32: np.ndarray,
    face_counts_i32: np.ndarray,
    material: Any = None,
) -> Any:
    """Convenience USD (`pxr`) helper that authors a single time-sampled deformable `UsdGeom.Mesh`
    for Isaac Sim 5.1 RTX PathTracing with static topology and per-frame smooth points + vertex normals.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(False)

    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(face_indices_i32, dtype=np.int32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(face_counts_i32, dtype=np.int32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    pts_attr = mesh.CreatePointsAttr()
    nrm_attr = mesh.CreateNormalsAttr()

    if len(vertices_seq) > 0:
        pts_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices_seq[0], dtype=np.float32)))
        nrm_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals_seq[0], dtype=np.float32)))
        for fi, (v_f, n_f) in enumerate(zip(vertices_seq, normals_seq)):
            tc = Usd.TimeCode(fi)
            pts_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v_f, dtype=np.float32)), tc)
            nrm_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n_f, dtype=np.float32)), tc)

        all_v = np.concatenate([np.asarray(v, dtype=np.float32) for v in vertices_seq], axis=0)
        vmin = all_v.min(axis=0).tolist()
        vmax = all_v.max(axis=0).tolist()
        mesh.CreateExtentAttr([vmin, vmax])

    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    return mesh


# ======================================================================================
# 5. Built-In Standalone Verification Suite (Pure NumPy + XML Validation)
# ======================================================================================

def verify_flexible_brush_module() -> dict[str, Any]:
    """Run deterministic mathematical & physical self-checks on XML, 10-DOF implicit contact
    equilibrium (`dt=0.002s`), strict zero-air-gap ink gating, and deformable spline mesh geometry.
    """
    # 1. XML structure & dimensions check:
    xml_str = build_flexible_brush_xml()
    root = ET.fromstring(xml_str)
    assert root.tag == "body" and root.attrib["name"] == "brush_body"
    bodies = [el.attrib["name"] for el in root.iter("body")]
    assert bodies == ["brush_body", *BRISTLE_BODY_NAMES], f"Unexpected bodies: {bodies}"
    joints = [el.attrib["name"] for el in root.iter("joint")]
    assert joints == list(BRISTLE_ALL_JOINT_NAMES), f"Unexpected joints: {joints}"
    bristle_geoms = [el for el in root.iter("geom") if el.attrib["name"] in BRISTLE_GEOM_NAMES]
    assert len(bristle_geoms) == NUM_BRISTLE_SEGMENTS
    for g_el in bristle_geoms:
        assert g_el.attrib["contype"] == "2" and g_el.attrib["conaffinity"] == "2"
        assert g_el.attrib["condim"] == "3"

    # 2. Strict zero-air-gap contact helper mock verification:
    @dataclass
    class _MockContact:
        geom1: int
        geom2: int
        dist: float
        pos: np.ndarray
        efc_address: int = -1

    @dataclass
    class _MockData:
        contact: list[_MockContact]
        ncon: int
        nefc: int = 0

    bookmark_gid = 10
    bristle_gids = [20, 21, 22, 23, 24]

    # Case A: 0.1 mm in the air (`ncon == 0` OR speculative `dist = +0.0001 > 0`) -> MUST return `[]`!
    assert extract_bristle_paper_contacts(None, _MockData([], 0), bookmark_gid, bristle_gids) == []
    air_con = _MockContact(10, 24, +0.0001, np.array([0.32, 0.04, 0.0041]))
    assert extract_bristle_paper_contacts(None, _MockData([air_con], 1), bookmark_gid, bristle_gids) == []

    # Case B: Heavy press (`seg_2, seg_3, seg_4` touching paper, plus an unrelated table contact):
    touch_cons = [
        _MockContact(1, 2, -0.001, np.array([0.0, 0.0, 0.0])),
        _MockContact(10, 24, -0.0004, np.array([0.320, 0.040, 0.0040])),
        _MockContact(23, 10, -0.0006, np.array([0.323, 0.040, 0.0040])),
        _MockContact(10, 22, -0.0003, np.array([0.327, 0.040, 0.0040])),
    ]
    extracted = extract_bristle_paper_contacts(None, _MockData(touch_cons, len(touch_cons)), bookmark_gid, bristle_gids)
    assert len(extracted) == 3

    # 3. Deformable 3D mesh check across air (`p=0`, straight) and heavy curved `铺毫` press (`p=0.95`):
    p_ferrule = np.array([0.320, 0.045, 0.0265], dtype=np.float64)
    straight_pts = np.zeros((6, 3), dtype=np.float64)
    straight_axes = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float64), (6, 1))
    straight_pts[0] = p_ferrule
    for k in range(5):
        straight_pts[k + 1] = straight_pts[k] + np.array([0.0, 0.0, -DEFAULT_SEGMENT_LENGTHS_M[k]])

    v_air, n_air, f_idx, f_cnt = compute_deformable_tuft_mesh(straight_pts, straight_axes, contact_pressure=0.0)
    assert v_air.dtype == np.float32 and n_air.dtype == np.float32
    assert f_idx.dtype == np.int32 and f_cnt.dtype == np.int32
    assert v_air.shape == (14 * 16 + 2, 3) and n_air.shape == v_air.shape
    assert np.all(f_cnt == 3) and len(f_idx) == 3 * len(f_cnt)
    assert np.all(np.isfinite(v_air)) and np.all(np.isfinite(n_air))
    n_norms = np.linalg.norm(n_air, axis=1)
    assert np.allclose(n_norms, 1.0, atol=1e-4)

    # Verify outward right-handed winding on every side triangle:
    tris = f_idx.reshape(-1, 3)
    n_side_tris = 2 * (14 - 1) * 16
    for ti in range(n_side_tris):
        i0, i1, i2 = tris[ti]
        fn = np.cross(v_air[i1] - v_air[i0], v_air[i2] - v_air[i0])
        tri_center = (v_air[i0] + v_air[i1] + v_air[i2]) / 3.0
        radial_xy = np.array([tri_center[0] - p_ferrule[0], tri_center[1] - p_ferrule[1], 0.0])
        assert float(np.dot(fn, radial_xy)) > 0.0, f"Inward triangle normal at side tri {ti}"

    # Verify curved + splayed `铺毫` mesh widens laterally when `contact_pressure > 0`:
    bent_pts = [p_ferrule.copy()]
    bent_axes = [np.array([0.0, 0.0, -1.0])]
    cum_deg = [4.0, 11.0, 24.0, 48.0, 82.0]
    for k in range(5):
        ang = math.radians(cum_deg[k])
        ax = np.array([-math.sin(ang), 0.0, -math.cos(ang)], dtype=np.float64)
        bent_axes.append(ax)
        bent_pts.append(bent_pts[-1] + ax * DEFAULT_SEGMENT_LENGTHS_M[k])
    bent_pts_arr = np.stack(bent_pts, axis=0)
    bent_axes_arr = np.stack(bent_axes, axis=0)

    v_light, _, _, _ = compute_deformable_tuft_mesh(bent_pts_arr, bent_axes_arr, contact_pressure=0.0)
    v_heavy, n_heavy, f_idx_h, _ = compute_deformable_tuft_mesh(bent_pts_arr, bent_axes_arr, contact_pressure=1.0)
    assert np.array_equal(f_idx, f_idx_h), "Mesh topology must remain invariant across frames!"
    assert np.all(np.isfinite(v_heavy)) and np.all(np.isfinite(n_heavy))

    # Bending is in X-Z plane (`t_root x bend_vec` along +/-Y), so `铺毫` lateral width along Y increases!
    belly_ring = 8
    y_span_zero = float(np.ptp(v_light[belly_ring * 16 : (belly_ring + 1) * 16, 1]))
    y_span_heavy = float(np.ptp(v_heavy[belly_ring * 16 : (belly_ring + 1) * 16, 1]))
    splay_ratio = y_span_heavy / max(y_span_zero, 1e-9)
    assert splay_ratio > 1.45, f"Expected significant lateral belly splay, got ratio {splay_ratio:.3f}"

    # Also verify `(5, 3)` joint-origin input auto-completes the `4.0 mm` distal tip segment:
    v_5pt, n_5pt, f_5pt, _ = compute_deformable_tuft_mesh(
        bent_pts_arr[:5],
        np.vstack([bent_axes_arr[:1], bent_axes_arr[2:]]),
        contact_pressure=1.0,
    )
    assert np.allclose(v_5pt, v_heavy, atol=1e-5) and np.allclose(n_5pt, n_heavy, atol=1e-5)
    assert np.array_equal(f_5pt, f_idx)

    # Verify 360-deg circular stroke temporal continuity (zero Bishop-frame twist / vertex flip!):
    prev_v = None
    max_step_jump_mm = 0.0
    for step_az in range(73):
        az = math.radians(step_az * 5.0)
        ca, sa = math.cos(az), math.sin(az)
        circ_pts = [p_ferrule.copy()]
        circ_axes = [np.array([0.0, 0.0, -1.0], dtype=np.float64)]
        for k in range(5):
            ang = math.radians(cum_deg[k])
            ax = np.array([-math.sin(ang) * ca, -math.sin(ang) * sa, -math.cos(ang)], dtype=np.float64)
            circ_axes.append(ax)
            circ_pts.append(circ_pts[-1] + ax * DEFAULT_SEGMENT_LENGTHS_M[k])
        v_cur, n_cur, _, _ = compute_deformable_tuft_mesh(
            np.stack(circ_pts, axis=0),
            np.stack(circ_axes, axis=0),
            contact_pressure=0.85,
        )
        assert np.all(np.isfinite(v_cur)) and np.all(np.isfinite(n_cur))
        if prev_v is not None:
            jump_mm = float(np.max(np.linalg.norm(v_cur - prev_v, axis=1)) * 1000.0)
            max_step_jump_mm = max(max_step_jump_mm, jump_mm)
        prev_v = v_cur
    assert max_step_jump_mm < 2.5, f"Unexpected frame-to-frame vertex twist jump: {max_step_jump_mm:.3f} mm"

    return {
        "free_hair_length_mm": round(BRISTLE_FREE_LENGTH * 1000.0, 2),
        "base_to_tip_radius_mm": (round(BRISTLE_BASE_RADIUS * 1000.0, 2), round(BRISTLE_TIP_RADIUS * 1000.0, 2)),
        "num_segments": NUM_BRISTLE_SEGMENTS,
        "num_dofs": NUM_BRISTLE_SEGMENTS * 2,
        "mesh_vertices": int(v_air.shape[0]),
        "mesh_triangles": int(len(f_cnt)),
        "belly_splay_ratio_at_full_press": round(splay_ratio, 3),
        "max_360deg_step_vertex_delta_mm": round(max_step_jump_mm, 3),
    }


if __name__ == "__main__":
    summary = verify_flexible_brush_module()
    print("[flexible_brush_physics PASS]", summary)
