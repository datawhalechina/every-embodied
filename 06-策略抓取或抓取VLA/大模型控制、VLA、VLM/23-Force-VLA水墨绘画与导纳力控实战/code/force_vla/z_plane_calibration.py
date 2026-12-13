"""Layer-3: 3-Point (or N-Point) F/T Touch-Off Z-Plane Calibration for AIRBOT P7 + G2P.

Probes 3+ corners of the bookmark canvas by gently lowering the brush until the
6-axis wrist/G2P F/T sensor detects contact (fz >= fz_threshold_N, default 0.08 N),
compensates for the calibrated bristle elastic deflection pen(fz), and fits the
planar bookmark surface:

    z_nom(x, y) = z0 + a_x * (x - x0) + a_y * (y - y0)

via least squares. Supports saving/loading JSON compatible with the real AIRBOT P7
P7VenuePaintingController calibration schema (paper_top_z, slope_dz_dx, slope_dz_dy).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from painting_vla_force_env import PaintingVLAForceEnv


DEFAULT_PROBE_CORE_PTS_MM: list[tuple[float, float]] = [
    (10.0, 22.0),     # Top-left corner (inside safe margin)
    (44.5, 22.0),     # Top-right corner
    (27.25, 145.0),   # Bottom-center (above 15 mm metal clamp)
]


def fz_to_bristle_pen_m(fz_n: float) -> float:
    """Inverse of pen_m_to_elastic_fz(pen_m) for da Vinci #4 sable bristle (N -> m).

    Forward model (0..5 mm): fz = 120 * pen + 15000 * pen^2
    Above 5 mm (fz > 0.975 N): fz = 0.975 + 800 * (pen - 0.005)
    """
    fz = max(0.0, float(fz_n))
    if fz <= 0.0:
        return 0.0
    if fz <= 0.975:
        disc = 120.0 * 120.0 + 4.0 * 15000.0 * fz
        return float((-120.0 + math.sqrt(disc)) / (2.0 * 15000.0))
    return float(0.005 + (fz - 0.975) / 800.0)


@dataclass
class ProbeSample:
    idx: int
    core_x_mm: float
    core_y_mm: float
    world_x: float
    world_y: float
    tip_z_at_trigger: float
    fz_at_trigger_N: float
    elastic_comp_mm: float
    z_surface_est: float
    z_ground_truth: float
    err_mm: float
    contact_detected: bool


@dataclass
class ZPlaneCalibration:
    x0: float
    y0: float
    z0: float
    a_x: float
    a_y: float
    fz_threshold_N: float
    probe_points: list[dict[str, Any]]
    residual_rms_mm: float
    residual_max_mm: float
    z0_error_mm: float
    gt_z0: float
    gt_a_x: float
    gt_a_y: float
    created_at: str
    method: str = "ft_3point_touch_off_ols"

    def z_at(self, x: float, y: float) -> float:
        """Predict paper surface Z height (m) at world desk coordinate (x, y)."""
        return float(self.z0 + self.a_x * (x - self.x0) + self.a_y * (y - self.y0))

    def press_to_target_z(self, press: float, x: float, y: float) -> float:
        """Calibrated analog of P7VenuePaintingController.press_to_target_z."""
        p = float(np.clip(press, 0.06, 1.0))
        depth = 0.0014 + 0.0028 * p
        return self.z_at(x, y) - depth

    def to_airbot_p7_dict(self) -> dict[str, Any]:
        """Return dict compatible with P7VenuePaintingController._apply_calibration_dict."""
        return {
            "paper_top_z": round(float(self.z0), 6),
            "slope_dz_dx": round(float(self.a_x), 6),
            "slope_dz_dy": round(float(self.a_y), 6),
            "z_plane_ref_xy": [round(float(self.x0), 6), round(float(self.y0), 6)],
            "calibration_meta": asdict(self),
        }

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_airbot_p7_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "ZPlaneCalibration":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if "calibration_meta" in raw and isinstance(raw["calibration_meta"], dict):
            return cls(**raw["calibration_meta"])
        ref_xy = raw.get("z_plane_ref_xy", [0.5265, 0.0165])
        return cls(
            x0=float(ref_xy[0]),
            y0=float(ref_xy[1]),
            z0=float(raw["paper_top_z"]),
            a_x=float(raw.get("slope_dz_dx", 0.0)),
            a_y=float(raw.get("slope_dz_dy", 0.0)),
            fz_threshold_N=float(raw.get("fz_threshold_N", 0.08)),
            probe_points=list(raw.get("probe_points", [])),
            residual_rms_mm=float(raw.get("residual_rms_mm", 0.0)),
            residual_max_mm=float(raw.get("residual_max_mm", 0.0)),
            z0_error_mm=float(raw.get("z0_error_mm", 0.0)),
            gt_z0=float(raw.get("gt_z0", raw["paper_top_z"])),
            gt_a_x=float(raw.get("gt_a_x", raw.get("slope_dz_dx", 0.0))),
            gt_a_y=float(raw.get("gt_a_y", raw.get("slope_dz_dy", 0.0))),
            created_at=str(raw.get("created_at", datetime.now(timezone.utc).isoformat())),
        )


def fit_z_plane(
    points_xyz: list[tuple[float, float, float]],
    x0: float,
    y0: float,
) -> tuple[float, float, float]:
    """Least-squares fit of z(x, y) = z0 + a_x*(x - x0) + a_y*(y - y0)."""
    if len(points_xyz) < 3:
        raise ValueError(f"Need at least 3 non-collinear probe points, got {len(points_xyz)}")
    A = np.array([[1.0, p[0] - x0, p[1] - y0] for p in points_xyz], dtype=float)
    b = np.array([p[2] for p in points_xyz], dtype=float)
    coef, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3:
        raise ValueError("Probe points are collinear; cannot uniquely determine Z-plane.")
    return float(coef[0]), float(coef[1]), float(coef[2])


def _unperturbed_nom_z_at(env: PaintingVLAForceEnv, x: float, y: float) -> float:
    """Nominal unperturbed table/bookmark height (does NOT peek at hidden dz_bm)."""
    bm_cur = env.ctrl.layout["bookmark"]
    bm_base = env.base_layout["bookmark"]
    x_ref = float(bm_cur["x_core_top"]) + 0.0865
    y_ref = float(bm_cur["y_mid"])
    return float(
        bm_base["paper_top_z"]
        + bm_base["slope_dz_dx"] * (x - x_ref)
        + bm_base["slope_dz_dy"] * (y - y_ref)
    )


def run_ft_z_plane_calibration(
    env: PaintingVLAForceEnv,
    probe_core_pts_mm: list[tuple[float, float]] | None = None,
    fz_threshold_N: float = 0.08,
    step_dz_mm: float = 0.25,
    approach_clearance_mm: float = 8.0,
    max_probe_travel_mm: float = 22.0,
    frame_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[ZPlaneCalibration, dict[str, Any]]:
    """Run N-point (default 3-point) F/T touch-off Z-plane calibration in MuJoCo.

    Uses ONLY the 6-axis wrist/G2P F/T sensor (fz >= fz_threshold_N) to detect
    contact without peeking at the hidden perturbed paper height.
    """
    pts_mm = list(probe_core_pts_mm or DEFAULT_PROBE_CORE_PTS_MM)
    bm = env.ctrl.layout["bookmark"]
    x0 = float(bm["x_core_top"]) + 0.0865
    y0 = float(bm["y_mid"])

    prev_adm = env.enable_admittance
    env.enable_admittance = False  # Pure stiff touch-off probing

    samples: list[ProbeSample] = []
    fz_hist: list[float] = []
    dz_adm_hist: list[float] = []
    steps_used = 0
    over_press_start = int(env.over_press_steps)
    over_press_steps = 0
    vessel_col_start = env.vessel_collisions

    q_cur = env.ctrl.q_current.copy()

    def _move_interp(target_xyz: tuple[float, float, float], n_steps: int, phase_note: str) -> dict[str, Any]:
        nonlocal q_cur, steps_used, over_press_steps
        q_tgt, _ = env.ctrl.solve_brush_ik(target_xyz, q_cur)
        last_info: dict[str, Any] = {}
        for k in range(1, n_steps + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * (k / n_steps))
            q_k = q_cur * (1.0 - a) + q_tgt * a
            _, info = env.step(np.concatenate([q_k, [0.0]]))
            steps_used += 1
            fz = float(info["wrench"][2])
            fz_hist.append(fz)
            dz_adm_hist.append(float(info["dz_adm_mm"]))
            over_press_steps = int(env.over_press_steps - over_press_start)
            if frame_callback is not None:
                frame_callback({"info": info, "phase_note": phase_note})
            last_info = info
        q_cur = q_tgt
        return last_info

    for idx, (cx_mm, cy_mm) in enumerate(pts_mm):
        wx, wy = env.ctrl.core_mm_to_desk_xy(cx_mm, cy_mm)
        z_nom = _unperturbed_nom_z_at(env, wx, wy)
        z_travel = z_nom + 0.032
        z_start = z_nom + approach_clearance_mm / 1000.0

        # 1. Safe high transit (prevents joint-space arc from dipping into board), then approach
        if idx == 0:
            _move_interp((wx, wy, 0.078), 16, f"Calib P{idx+1}/{len(pts_mm)}: safe transit")
        _move_interp((wx, wy, z_travel), 8 if idx == 0 else 10, f"Calib P{idx+1}/{len(pts_mm)}: move XY")
        _move_interp((wx, wy, z_start), 6, f"Calib P{idx+1}/{len(pts_mm)}: approach")

        # 2. Gentle downward touch-off until F/T sensor reports fz >= fz_threshold_N
        n_probe_max = max(10, int(round(max_probe_travel_mm / step_dz_mm)))
        dz_step_m = step_dz_mm / 1000.0
        z_cmd = z_start
        contact_detected = False
        trigger_tip_z = z_start
        trigger_fz = 0.0

        for _ in range(n_probe_max):
            z_cmd -= dz_step_m
            q_tgt, _ = env.ctrl.solve_brush_ik((wx, wy, z_cmd), q_cur)
            _, info = env.step(np.concatenate([q_tgt, [0.0]]))
            q_cur = q_tgt
            steps_used += 1
            fz = float(info["wrench"][2])
            fz_hist.append(fz)
            dz_adm_hist.append(float(info["dz_adm_mm"]))
            over_press_steps = int(env.over_press_steps - over_press_start)
            if frame_callback is not None:
                frame_callback({"info": info, "phase_note": f"Calib P{idx+1}/{len(pts_mm)}: probing Fz={fz:.2f}N"})

            if fz >= fz_threshold_N:
                contact_detected = True
                tip = env.data.site_xpos[env.ctrl.site_brush_tip].copy()
                trigger_tip_z = float(tip[2])
                trigger_fz = fz
                break

        # Compensate bristle elastic deflection at the trigger force
        elastic_comp_m = fz_to_bristle_pen_m(trigger_fz)
        z_est = trigger_tip_z + elastic_comp_m
        z_gt = float(env.ctrl.z_paper_at(wx, wy))
        err_mm = (z_est - z_gt) * 1000.0

        samples.append(
            ProbeSample(
                idx=idx + 1,
                core_x_mm=round(cx_mm, 2),
                core_y_mm=round(cy_mm, 2),
                world_x=round(wx, 5),
                world_y=round(wy, 5),
                tip_z_at_trigger=round(trigger_tip_z, 6),
                fz_at_trigger_N=round(trigger_fz, 4),
                elastic_comp_mm=round(elastic_comp_m * 1000.0, 3),
                z_surface_est=round(z_est, 6),
                z_ground_truth=round(z_gt, 6),
                err_mm=round(err_mm, 3),
                contact_detected=contact_detected,
            )
        )

        # 3. Retract cleanly to travel height
        _move_interp((wx, wy, z_travel), 6, f"Calib P{idx+1}/{len(pts_mm)}: retract")

    env.enable_admittance = prev_adm

    fit_pts = [(s.world_x, s.world_y, s.z_surface_est) for s in samples if s.contact_detected]
    z0_fit, ax_fit, ay_fit = fit_z_plane(fit_pts, x0=x0, y0=y0)

    # Evaluate calibration accuracy across a dense 5x5 grid on the bookmark
    grid_errs_mm: list[float] = []
    for cx in np.linspace(6.0, bm["core_w_mm"] - 6.0, 5):
        for cy in np.linspace(16.0, bm["core_h_mm"] - 20.0, 5):
            gx, gy = env.ctrl.core_mm_to_desk_xy(float(cx), float(cy))
            z_pred = z0_fit + ax_fit * (gx - x0) + ay_fit * (gy - y0)
            z_true = float(env.ctrl.z_paper_at(gx, gy))
            grid_errs_mm.append((z_pred - z_true) * 1000.0)

    res_rms = float(np.sqrt(np.mean(np.square(grid_errs_mm))))
    res_max = float(np.max(np.abs(grid_errs_mm)))
    gt_z0 = float(bm["paper_top_z"])
    gt_ax = float(bm["slope_dz_dx"])
    gt_ay = float(bm["slope_dz_dy"])
    z0_err_mm = (z0_fit - gt_z0) * 1000.0

    calib = ZPlaneCalibration(
        x0=round(x0, 6),
        y0=round(y0, 6),
        z0=round(z0_fit, 6),
        a_x=round(ax_fit, 6),
        a_y=round(ay_fit, 6),
        fz_threshold_N=float(fz_threshold_N),
        probe_points=[asdict(s) for s in samples],
        residual_rms_mm=round(res_rms, 3),
        residual_max_mm=round(res_max, 3),
        z0_error_mm=round(z0_err_mm, 3),
        gt_z0=round(gt_z0, 6),
        gt_a_x=round(gt_ax, 6),
        gt_a_y=round(gt_ay, 6),
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    stage_metrics = {
        "stage": "z_calibrate",
        "prompt": "3-point F/T touch-off Z-plane calibration",
        "steps": steps_used,
        "fz_mean_N": round(float(np.mean(fz_hist)) if fz_hist else 0.0, 4),
        "fz_max_N": round(float(np.max(fz_hist)) if fz_hist else 0.0, 4),
        "over_press_steps": int(over_press_steps),
        "max_abs_dz_adm_mm": round(float(np.max(np.abs(dz_adm_hist))) if dz_adm_hist else 0.0, 3),
        "vessel_collisions": int(env.vessel_collisions - vessel_col_start),
        "all_probes_contacted": all(s.contact_detected for s in samples),
        "residual_rms_mm": calib.residual_rms_mm,
        "residual_max_mm": calib.residual_max_mm,
        "z0_error_mm": calib.z0_error_mm,
        "recovered_dz_mm": round((calib.z0 - float(env.base_layout["bookmark"]["paper_top_z"])) * 1000.0, 3),
        "gt_dz_mm": round(float(env.perturbation.get("dz_bm_mm", 0.0)), 3),
        "stage_success": bool(
            all(s.contact_detected for s in samples)
            and (calib.residual_rms_mm < 0.3)
            and (over_press_steps == 0)
        ),
    }
    return calib, stage_metrics


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Standalone 3-point F/T Z-plane calibration test")
    ap.add_argument("--dz-bm-mm", type=float, default=2.2)
    ap.add_argument("--dx-bm-mm", type=float, default=4.0)
    ap.add_argument("--dy-bm-mm", type=float, default=-3.0)
    ap.add_argument("--fz-threshold", type=float, default=0.08)
    ap.add_argument("--out", type=str, default=str((Path(__file__).resolve().parent.parent / "outputs" / "force_vla" / "reports" / "z_plane_calibration.json")))
    args = ap.parse_args()

    env = PaintingVLAForceEnv(obs_size=224, fps=15, seed=42, enable_admittance=True)
    env.reset(
        "skill_b1_align",
        seed=42,
        perturbation={
            "dz_bm_mm": args.dz_bm_mm,
            "dx_bm_mm": args.dx_bm_mm,
            "dy_bm_mm": args.dy_bm_mm,
        },
    )
    # Keep brush dry during calibration
    env.ctrl.canvas.reset()
    calib, metrics = run_ft_z_plane_calibration(env, fz_threshold_N=args.fz_threshold)
    out_p = calib.save_json(args.out)
    print(json.dumps({"saved_to": str(out_p), "metrics": metrics, "calibration": calib.to_airbot_p7_dict()}, indent=2))