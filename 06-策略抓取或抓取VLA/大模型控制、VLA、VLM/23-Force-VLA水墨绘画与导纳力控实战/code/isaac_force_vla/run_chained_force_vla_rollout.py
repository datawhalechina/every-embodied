"""End-to-End Chained 3-Layer Force-VLA Rollout (Layer-1 Planner + Layer-3a 3-Pt F/T Z-Calib +
Layer-2 LIVE pi05_force_v1 (15 Hz) + Layer-3b 500 Hz Hybrid Z-Admittance) +
1:1 Factory CAD AIRBOT P7 / Deformable Bristle / 3D Shallow-Water Fluid / Viscoelastic Sponge
Synchronization for Isaac Sim 5.1 RTX Chinese Study Room Rendering.

Strictly isolated inside `/data/Data14TB2/ddc_painting_vla_force/isaac_force_vla/`.
Never modifies `/data/Data14TB2/ddc_painting_vla/` or `/data/Data14TB2/AAA/bookmark_painting/`.
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ["MUJOCO_GL"] = "egl"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import cv2
import mujoco
import numpy as np
import torch
from PIL import Image

OUT_DIR = Path("/data/Data14TB2/ddc_painting_vla_force/isaac_force_vla")
FORCE_ROOT = Path("/data/Data14TB2/ddc_painting_vla_force")
HF_DIR = Path("/data/Data14TB2/ddc_painting_vla/p7_high_fidelity_sim")
CKPT_PATH = FORCE_ROOT / "runs/pi05_force_v1/checkpoints/004000/pretrained_model"

for _p in (str(FORCE_ROOT), str(HF_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from llm_bookmark_planner import DEFAULT_THEME, generate_bookmark_plan  # noqa: E402
from painting_vla_force_env import P7_STANDBY_JOINTS, PaintingVLAForceEnv, TASKS  # noqa: E402
from full_bookmark_orchestrator import (  # noqa: E402
    _generate_calibrated_stage_trajectory,
    _target_pts_for_stage,
)
from z_plane_calibration import ZPlaneCalibration, run_ft_z_plane_calibration  # noqa: E402
from flexible_brush_physics import (  # noqa: E402
    compute_deformable_tuft_mesh,
    get_bristle_chain_world_state,
)
from fluid_wash_sim import BowlFluidSimulator, SpongePhysicsState  # noqa: E402
from build_p7_cad_venue_scene import OUT_XML as CAD_BASE_XML  # noqa: E402

FPS = 15
CAD_PHYSICS_DT = 0.002

# Unseen test perturbation matching run_full_bookmark_pi05_demo.sh
PERTURBATION = {
    "dx_bm_mm": 4.0,
    "dy_bm_mm": -3.0,
    "dyaw_bm_deg": 0.0,
    "dz_bm_mm": 2.2,
    "dx_pal_mm": 0.0,
    "dy_pal_mm": 0.0,
    "dyaw_pal_deg": 0.0,
}

INK_RGB01: dict[str, tuple[float, float, float]] = {
    "clean": (0.24, 0.19, 0.15),
    "scarlet": (0.82, 0.14, 0.12),
    "sepia": (0.10, 0.09, 0.10),
}


def load_pi05_force(ckpt_path: Path, n_action_steps: int = 10, device: torch.device = torch.device("cuda")):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    t0 = time.perf_counter()
    print(f"[pi05] Loading {ckpt_path} on {device} ...", flush=True)
    policy = PI05Policy.from_pretrained(str(ckpt_path))
    policy.config.n_action_steps = int(n_action_steps)
    policy.eval()
    policy.to(device)
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(ckpt_path),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    print(f"[pi05] Loaded cleanly in {time.perf_counter() - t0:.1f}s", flush=True)
    return policy, pre, post


def infer_pi05_step(policy, pre, post, obs: dict[str, Any], prompt: str) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    frame_in = {
        "observation.images.top": torch.from_numpy(obs["observation.images.top"]).permute(2, 0, 1).float() / 255.0,
        "observation.images.wrist": torch.from_numpy(obs["observation.images.wrist"]).permute(2, 0, 1).float() / 255.0,
        "observation.state": torch.from_numpy(obs["observation.state"]).float(),
        "task": str(prompt),
    }
    batch = pre(frame_in)
    with torch.inference_mode():
        action = policy.select_action(batch)
    action = post(action)
    act_np = action.squeeze(0).detach().cpu().numpy().astype(float)
    ms = (time.perf_counter() - t0) * 1000.0
    q_target = act_np[:7]
    fz_target = float(np.clip(act_np[7], 0.0, 1.2)) if act_np.shape[0] >= 8 else 0.0
    return q_target, fz_target, ms


def run_live_chained_rollout() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute the full 7-stage continuous Force-VLA rollout with LIVE pi05_force_v1 +
    3-Point F/T Z-Plane Calibration + 500 Hz Hybrid Z-Admittance.
    """
    t_start = time.perf_counter()
    plan = generate_bookmark_plan(theme=DEFAULT_THEME, use_llm=False)
    subtasks = plan["subtasks"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, pre, post = load_pi05_force(CKPT_PATH, n_action_steps=10, device=device)

    env = PaintingVLAForceEnv(obs_size=224, fps=FPS, seed=42, enable_admittance=True)
    env.reset("skill_b1_align", seed=42, perturbation=PERTURBATION)
    # Start cleanly from blank antique bookmark & dry brush (NEVER reset canvas across stages!)
    env.ctrl.canvas.reset()
    env.ctrl._upload_canvas_to_mujoco_tex()

    frames_log: list[dict[str, Any]] = []
    stage_status = ["WAIT"] * len(subtasks)
    stage_reports: list[dict[str, Any]] = []
    calib: ZPlaneCalibration | None = None
    cur_ink = "clean"

    def _record_step(
        stage_idx: int,
        stage_name: str,
        backend: str,
        prompt: str,
        info: dict[str, Any],
        note: str = "",
    ) -> None:
        tip = env.data.site_xpos[env.ctrl.site_brush_tip].copy()
        wx, wy, wz = float(tip[0]), float(tip[1]), float(tip[2])
        z_paper_gt = float(env.ctrl.z_paper_at(wx, wy))
        bm_cur = env.ctrl.layout["bookmark"]
        # Check if tip is over bookmark horizontal region
        bm_pos_w = env.model.body_pos[env.bm_body_id].copy()
        in_bm_xy = (abs(wx - float(bm_pos_w[0])) <= 0.105) and (abs(wy - float(bm_pos_w[1])) <= 0.048)

        frames_log.append({
            "tip_xyz": tip.astype(np.float64),
            "h_above_paper_m": float(wz - z_paper_gt),
            "in_bm_xy": bool(in_bm_xy),
            "qpos_vla": env.data.qpos.copy().astype(np.float64),
            "fz_meas": float(info["wrench"][2]),
            "fz_target": float(info.get("fz_target", 0.0)),
            "dz_adm_mm": float(info.get("dz_adm_mm", 0.0)),
            "contact_flag": float(info.get("contact_flag", 0.0)),
            "stage_idx": int(stage_idx),
            "stage_name": str(stage_name),
            "stage_status": list(stage_status),
            "backend": str(backend),
            "prompt": str(prompt),
            "ink_color": str(cur_ink),
            "note": str(note),
            "over_press_total": int(env.over_press_steps),
            "collisions_total": int(env.vessel_collisions),
            "canvas_u8": cv2.resize(env.ctrl.canvas.rgb_u8(), (327, 1038), interpolation=cv2.INTER_AREA),
        })

    def _smooth_transit_q(q_goal: np.ndarray, n_steps: int, stage_idx: int, stage_name: str, prompt: str, note: str) -> None:
        q0 = env.ctrl.q_current.copy()
        max_dq = float(np.max(np.abs(q_goal - q0)))
        n_eff = max(int(n_steps), int(math.ceil(max_dq / 0.09)) + 4)
        for k in range(1, n_eff + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * (k / n_eff))
            q_k = (1.0 - a) * q0 + a * q_goal
            _, info = env.step(np.concatenate([q_k, [0.0]]))
            _record_step(stage_idx, stage_name, "layer3_transit", prompt, info, note=note)

    def _smooth_transit_xyz(
        tip_goal: tuple[float, float, float],
        n_steps: int,
        stage_idx: int,
        stage_name: str,
        prompt: str,
        note: str,
        ik_seed: np.ndarray | None = None,
    ) -> None:
        seed_q = np.array(ik_seed, dtype=float) if ik_seed is not None else env.ctrl.q_current.copy()
        q_goal, _ = env.ctrl.solve_brush_ik(tip_goal, seed_q)
        _smooth_transit_q(q_goal, n_steps, stage_idx, stage_name, prompt, note)

    q_lo = env.model.jnt_range[:7, 0] + 0.03
    q_hi = env.model.jnt_range[:7, 1] - 0.03
    bm_base = env.base_layout["bookmark"]

    # Record 3 clean initial frames at standby before Stage 1
    init_info = {"wrench": [0.0] * 6, "fz_target": 0.0, "dz_adm_mm": 0.0, "contact_flag": 0.0}
    for _ in range(3):
        _record_step(0, "z_calibrate", "layer3_ft_calibration", subtasks[0]["prompt"], init_info, note="Ready at standby")

    for idx, st in enumerate(subtasks):
        stage = str(st["stage"])
        prompt = str(st["prompt"])
        ink_color = st.get("ink_color")
        stage_status[idx] = "ACTIVE"
        print(f"\n[Chained Force-VLA] Stage {idx+1}/{len(subtasks)}: {stage} (ink={ink_color}) | '{prompt}'", flush=True)

        # ---- STAGE 1: Layer-3a 3-Point F/T Touch-Off Z-Plane Calibration ----
        if stage == "z_calibrate":
            def _calib_cb(payload: dict[str, Any]) -> None:
                _record_step(idx, stage, "layer3_ft_calibration", prompt, payload["info"], note=payload.get("phase_note", ""))

            calib, cal_metrics = run_ft_z_plane_calibration(env, fz_threshold_N=0.08, frame_callback=_calib_cb)
            cal_metrics["stage_idx"] = idx + 1
            cal_metrics["ink_color"] = None
            cal_metrics["backend"] = "layer3_ft_calibration"
            stage_reports.append(cal_metrics)
            stage_status[idx] = "DONE" if cal_metrics["stage_success"] else "FAIL"
            print(
                f"  -> z_calibrate succ={cal_metrics['stage_success']} recovered_dz={cal_metrics['recovered_dz_mm']:+.3f}mm "
                f"(GT {cal_metrics['gt_dz_mm']:+.2f}mm) RMS={cal_metrics['residual_rms_mm']:.3f}mm",
                flush=True,
            )
            # Smooth return to standby pose so Stage 2 pi05_force_v1 starts in-distribution
            _smooth_transit_q(np.array(P7_STANDBY_JOINTS, dtype=float), 10, idx, stage, prompt, "Calibrated -> Standby")
            continue

        assert calib is not None

        env.task_key = stage if stage in TASKS else "skill_b1_align"
        over_press_start = int(env.over_press_steps)
        col_start = int(env.vessel_collisions)
        contact_pts_start = len(env.contact_core_pts)
        fz_hist: list[float] = []
        fz_contact_hist: list[float] = []
        fz_tgt_contact_hist: list[float] = []
        dz_adm_hist: list[float] = []
        dip_min_xy_mm = 999.0
        dip_min_z_mm = 999.0
        dip_reached = False
        steps_stage = 0
        infer_ms_hist: list[float] = []

        # Decide live pi05_force_v1 vs calibrated Layer-3 primitive:
        # All 4 trained skills (b1_align, a2_sun, b2_dip[sepia], a1_bamboo) run LIVE on pi05_force_v1!
        # Stage 3 scarlet dip & Stage 5 wash_and_blot were not in pi05_force_v1's 4-task training set -> Layer-3 calibrated primitives.
        use_pi05 = (
            stage in ("skill_b1_align", "skill_a2_sun", "skill_a1_bamboo")
            or (stage == "skill_b2_dip" and ink_color == "sepia")
        )
        backend_used = "pi05_force_v1 (15Hz) + 500Hz Z-Adm" if use_pi05 else (
            "layer3_calibrated_primitive (scarlet_dip)" if stage == "skill_b2_dip" else "layer3_motion_primitive (wash_blot)"
        )

        if use_pi05:
            # Smooth continuous transit into the skill's canonical starting hover pose (ZERO canvas reset!)
            # Uses 3-Point F/T Calibrated plane `calib.z_at` (not oracle Z) + canonical P7_STANDBY_JOINTS IK seed!
            if stage in ("skill_a2_sun", "skill_a1_bamboo"):
                tip_now = env.data.site_xpos[env.ctrl.site_brush_tip].copy()
                if float(tip_now[2]) < 0.055:
                    _smooth_transit_xyz((float(tip_now[0]), float(tip_now[1]), 0.068), 8, idx, stage, prompt, "Lift clear")
                sx, sy = env.ctrl.core_mm_to_desk_xy(27.0, 102.0)
                sz = calib.z_at(sx, sy) + 0.048
                _smooth_transit_xyz(
                    (sx, sy, sz), 14, idx, stage, prompt, "Calibrated hover above bookmark",
                    ik_seed=np.array(P7_STANDBY_JOINTS, dtype=float),
                )
            elif stage == "skill_b2_dip":
                tip_now = env.data.site_xpos[env.ctrl.site_brush_tip].copy()
                if float(tip_now[2]) < 0.055:
                    _smooth_transit_xyz((float(tip_now[0]), float(tip_now[1]), 0.068), 8, idx, stage, prompt, "Lift clear")
                _smooth_transit_q(np.array(P7_STANDBY_JOINTS, dtype=float), 14, idx, stage, prompt, "Standby -> pi0.5 dip")
            elif stage == "skill_b1_align":
                # Already at P7_STANDBY_JOINTS right after z_calibrate; ensure clean exact standby
                if float(np.max(np.abs(env.ctrl.q_current - np.array(P7_STANDBY_JOINTS)))) > 0.02:
                    _smooth_transit_q(np.array(P7_STANDBY_JOINTS, dtype=float), 12, idx, stage, prompt, "Standby -> pi0.5 align")

            torch.manual_seed(7)
            policy.reset()
            env.dz_adm = 0.0
            dz_cal_m = float(calib.z0 - bm_base["paper_top_z"])
            prev_fz_tgt = 0.0
            max_steps = int(TASKS[stage]["max_steps"])

            for k_step in range(max_steps):
                obs = env.get_obs()
                q_tgt, fz_tgt, ms = infer_pi05_step(policy, pre, post, obs, prompt)
                infer_ms_hist.append(ms)

                # Clean Layer-3a -> Layer-3b rising-edge handoff:
                # On the exact transition from hover (<=0.05N) into brushstroke contact (>0.05N),
                # seed 500 Hz Z-admittance with 85% of the 3-point F/T calibrated height shift `dz_cal_m`
                # so the brush lands softly at target Fz without any first-contact impact spike!
                if stage in ("skill_a2_sun", "skill_a1_bamboo") and prev_fz_tgt <= 0.05 and fz_tgt > 0.05:
                    env.dz_adm = float(np.clip(0.85 * dz_cal_m, -0.004, 0.005))
                prev_fz_tgt = fz_tgt

                _, info = env.step(np.concatenate([q_tgt, [fz_tgt]]))
                steps_stage += 1
                fz = float(info["wrench"][2])
                fz_hist.append(fz)
                if fz > 0.04:
                    fz_contact_hist.append(fz)
                if fz_tgt > 0.05:
                    fz_tgt_contact_hist.append(fz_tgt)
                dz_adm_hist.append(float(info["dz_adm_mm"]))

                if stage == "skill_b2_dip":
                    ckey = ink_color or "sepia"
                    cxy = env.ctrl.layout["palette_2x6"]["cells"][ckey]["xy"]
                    dip_z_mm = float(env.ctrl.layout["palette_2x6"]["dip_z"]) * 1000.0
                    tip = info["tip_xyz"]
                    d_xy = math.hypot(tip[0] - cxy[0], tip[1] - cxy[1]) * 1000.0
                    z_mm = tip[2] * 1000.0
                    dip_min_xy_mm = min(dip_min_xy_mm, d_xy)
                    if d_xy < 11.0:
                        dip_min_z_mm = min(dip_min_z_mm, z_mm)
                    if d_xy < 11.0 and z_mm <= dip_z_mm + 5.5 and not dip_reached:
                        dip_reached = True
                        cur_ink = ckey
                        env.ctrl.canvas.on_physical_palette_dip(ckey)

                _record_step(idx, stage, backend_used, prompt, info, note=f"pi0.5 step {k_step+1}/{max_steps}")
        else:
            waypoints = _generate_calibrated_stage_trajectory(env, stage, calib, ink_color=ink_color)
            for k_wp, (act_8d, hook) in enumerate(waypoints):
                _, info = env.step(act_8d)
                steps_stage += 1
                fz = float(info["wrench"][2])
                fz_hist.append(fz)
                if fz > 0.04:
                    fz_contact_hist.append(fz)
                dz_adm_hist.append(float(info["dz_adm_mm"]))

                if hook is not None:
                    if hook.startswith("dip:"):
                        ckey = hook.split(":", 1)[1]
                        cur_ink = ckey
                        env.ctrl.canvas.on_physical_palette_dip(ckey)
                    elif hook.startswith("wash:"):
                        cur_ink = "clean"
                        env.ctrl.canvas.on_physical_wash_swirl(int(hook.split(":", 1)[1]))
                    elif hook == "blot":
                        cur_ink = "clean"
                        env.ctrl.canvas.on_physical_sponge_blot(3, 0.8)

                if stage == "skill_b2_dip":
                    ckey = ink_color or "scarlet"
                    cxy = env.ctrl.layout["palette_2x6"]["cells"][ckey]["xy"]
                    dip_z_mm = float(env.ctrl.layout["palette_2x6"]["dip_z"]) * 1000.0
                    tip = info["tip_xyz"]
                    d_xy = math.hypot(tip[0] - cxy[0], tip[1] - cxy[1]) * 1000.0
                    z_mm = tip[2] * 1000.0
                    dip_min_xy_mm = min(dip_min_xy_mm, d_xy)
                    if d_xy < 9.0:
                        dip_min_z_mm = min(dip_min_z_mm, z_mm)
                    if d_xy < 9.0 and z_mm <= dip_z_mm + 4.5:
                        dip_reached = True

                _record_step(idx, stage, backend_used, prompt, info, note=f"step {k_wp+1}/{len(waypoints)}")

        # Per-stage evaluation (identical criteria to full_bookmark_orchestrator.py)
        stage_over_press = int(env.over_press_steps - over_press_start)
        stage_col = int(env.vessel_collisions - col_start)
        tip_end = env.data.site_xpos[env.ctrl.site_brush_tip].copy()

        rep: dict[str, Any] = {
            "stage_idx": idx + 1,
            "stage": stage,
            "prompt": prompt,
            "ink_color": ink_color,
            "backend": backend_used,
            "steps": steps_stage,
            "fz_mean_N": round(float(np.mean(fz_hist)) if fz_hist else 0.0, 4),
            "fz_contact_mean_N": round(float(np.mean(fz_contact_hist)) if fz_contact_hist else 0.0, 4),
            "fz_target_contact_mean_N": round(float(np.mean(fz_tgt_contact_hist)) if fz_tgt_contact_hist else 0.0, 4),
            "fz_max_N": round(float(np.max(fz_hist)) if fz_hist else 0.0, 4),
            "over_press_steps": stage_over_press,
            "max_abs_dz_adm_mm": round(float(np.max(np.abs(dz_adm_hist))) if dz_adm_hist else 0.0, 3),
            "vessel_collisions": stage_col,
        }
        if infer_ms_hist:
            rep["mean_infer_ms"] = round(float(np.mean(infer_ms_hist)), 2)

        if stage == "skill_b1_align":
            tx, ty = env.ctrl.core_mm_to_desk_xy(27.25, 78.0)
            tz = env.ctrl.z_paper_at(tx, ty) + 0.004
            xy_err = math.hypot(float(tip_end[0]) - tx, float(tip_end[1]) - ty) * 1000.0
            z_err = abs(float(tip_end[2]) - tz) * 1000.0
            ok = (xy_err < 6.0) and (z_err < 5.0) and (stage_col == 0) and (stage_over_press == 0)
            rep.update({"final_xy_err_mm": round(xy_err, 2), "final_z_err_mm": round(z_err, 2), "stage_success": bool(ok)})
        elif stage == "skill_b2_dip":
            end_z_mm = float(tip_end[2]) * 1000.0
            ok = dip_reached and (end_z_mm >= 35.0) and (stage_col == 0) and (stage_over_press == 0)
            rep.update({
                "dip_min_xy_mm": round(dip_min_xy_mm, 2),
                "dip_min_z_mm": round(dip_min_z_mm, 2),
                "end_lift_z_mm": round(end_z_mm, 2),
                "dip_reached": bool(dip_reached),
                "stage_success": bool(ok),
            })
        elif stage in ("skill_a2_sun", "skill_a1_bamboo"):
            stage_pts = env.contact_core_pts[contact_pts_start:]
            tgt_pts = _target_pts_for_stage(stage)
            if stage_pts and tgt_pts:
                c_arr = np.array(stage_pts, dtype=float)
                t_arr = np.array(tgt_pts, dtype=float)
                d_c2t = np.min(np.linalg.norm(c_arr[:, None, :] - t_arr[None, :, :], axis=2), axis=1)
                d_t2c = np.min(np.linalg.norm(t_arr[:, None, :] - c_arr[None, :, :], axis=2), axis=1)
                mean_err = float(np.mean(d_c2t))
                cov_pct = float(np.mean(d_t2c < 6.0) * 100.0)
            else:
                mean_err, cov_pct = 999.0, 0.0
            ok = (mean_err < 5.5) and (cov_pct >= 70.0) and (stage_col == 0) and (stage_over_press == 0) and (rep["fz_max_N"] <= 1.25)
            rep.update({
                "contact_pts": len(stage_pts),
                "mean_err_mm": round(mean_err, 2),
                "coverage_pct": round(cov_pct, 1),
                "stage_success": bool(ok),
            })
        elif stage == "wash_and_blot":
            ok = (stage_col == 0) and (stage_over_press == 0) and (env.ctrl.canvas.total_washes >= 1) and (env.ctrl.canvas.total_blots >= 1)
            rep.update({
                "total_washes": int(env.ctrl.canvas.total_washes),
                "total_blots": int(env.ctrl.canvas.total_blots),
                "stage_success": bool(ok),
            })

        stage_reports.append(rep)
        stage_status[idx] = "DONE" if rep["stage_success"] else "FAIL"
        print(
            f"  -> {stage:15s} [{backend_used}] succ={rep['stage_success']} steps={steps_stage} "
            f"Fz(contact/max)={rep['fz_contact_mean_N']:.2f}/{rep['fz_max_N']:.2f}N "
            f"overP={stage_over_press} dzAdmMax={rep['max_abs_dz_adm_mm']:.2f}mm "
            + (f"cov={rep.get('coverage_pct')}% err={rep.get('mean_err_mm')}mm" if "coverage_pct" in rep else "")
            + (f"dipXY={rep.get('dip_min_xy_mm')}mm" if "dip_min_xy_mm" in rep else "")
            + (f"xyErr={rep.get('final_xy_err_mm')}mm zErr={rep.get('final_z_err_mm')}mm" if "final_xy_err_mm" in rep else ""),
            flush=True,
        )

    # Smooth lift & park to unobstructed Admire Pose (20 frames lingering on completed bookmark!)
    tip_end = env.data.site_xpos[env.ctrl.site_brush_tip].copy()
    _smooth_transit_xyz((float(tip_end[0]), float(tip_end[1]), 0.080), 8, len(subtasks) - 1, "admire_complete", "Painting complete", "Lifting off bookmark")
    _smooth_transit_q(np.array(P7_STANDBY_JOINTS, dtype=float), 12, len(subtasks) - 1, "admire_complete", "Painting complete", "Admire Pose")
    final_info = {"wrench": env.wrench_ema.tolist(), "fz_target": 0.0, "dz_adm_mm": 0.0, "contact_flag": 0.0}
    for _ in range(18):
        _record_step(len(subtasks) - 1, "admire_complete", "complete", "《行路 · 映日墨竹》 Complete", final_info, note="Completed via Chained Force-VLA")

    # Save final painted bookmark canvas PNG
    final_canvas_u8 = env.ctrl.canvas.rgb_u8()
    Image.fromarray(final_canvas_u8).save(OUT_DIR / "chained_force_vla_canvas.png")

    # Release GPU VRAM cleanly BEFORE CAD sync / Isaac Sim!
    del policy, pre, post
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    passed = sum(1 for r in stage_reports if r["stage_success"])
    report = {
        "mode": "chained_pi05_force_v1_plus_3pt_calib_plus_500hz_admittance",
        "checkpoint": str(CKPT_PATH),
        "theme": plan["theme"],
        "perturbation": dict(env.perturbation),
        "calibration": calib.to_airbot_p7_dict() if calib is not None else None,
        "layout_world": {
            "bm_pos": env.model.body_pos[env.bm_body_id].tolist(),
            "bm_quat": env.model.body_quat[env.bm_body_id].tolist(),
            "pal_pos": env.model.body_pos[env.pal_body_id].tolist(),
            "pal_quat": env.model.body_quat[env.pal_body_id].tolist(),
            "bowl_pos": list(env.base_layout["wash_basin"]["pos"]),
            "sponge_pos": list(env.base_layout["sponge"]["pos"]),
        },
        "summary": {
            "all_stages_succeeded": passed == len(stage_reports),
            "passed_stages": passed,
            "total_stages": len(stage_reports),
            "total_frames": len(frames_log),
            "fps": FPS,
            "duration_s": round(len(frames_log) / FPS, 2),
            "total_over_press_steps": int(env.over_press_steps),
            "total_vessel_collisions": int(env.vessel_collisions),
            "calibration_residual_rms_mm": round(calib.residual_rms_mm, 3) if calib else None,
            "recovered_dz_mm": round((calib.z0 - env.base_layout["bookmark"]["paper_top_z"]) * 1000.0, 3) if calib else None,
            "gt_dz_mm": float(PERTURBATION["dz_bm_mm"]),
            "rollout_wall_s": round(time.perf_counter() - t_start, 2),
        },
        "plan_subtasks": subtasks,
        "stages": stage_reports,
    }
    (OUT_DIR / "chained_force_vla_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[Chained Force-VLA ROLLOUT DONE] {passed}/{len(stage_reports)} stages passed | "
        f"{len(frames_log)} frames ({len(frames_log)/FPS:.1f}s @ {FPS}fps) | "
        f"overP={env.over_press_steps} | col={env.vessel_collisions} | wall={report['summary']['rollout_wall_s']}s",
        flush=True,
    )
    return report, frames_log


def build_force_vla_cad_xml(layout_world: dict[str, Any], dz_bm_m: float) -> Path:
    """Create 1:1 layout-matched Factory CAD AIRBOT P7 URDF V5 + 5-Segment Deformable Sable Bristle
    MuJoCo XML inside `isaac_force_vla/` matching `PaintingVLAForceEnv`'s exact desk coordinates
    (bookmark at +0.3485,-0.003 raised by +dz_bm_m on a visible wooden calibration riser,
    palette at +0.355,-0.128, yellow sponge at +0.320,+0.095, chrome wash basin at +0.345,+0.172,
    RDK S600 at +0.445,-0.270).
    """
    xml_txt = CAD_BASE_XML.read_text(encoding="utf-8")
    for fname in ("display_bamboo_bookmark.png", "venue_live_sponge.png", "venue_live_water.png", "venue_live_canvas.png"):
        xml_txt = xml_txt.replace(f'file="{fname}"', f'file="{HF_DIR / fname}"')

    bm_x, bm_y = float(layout_world["bm_pos"][0]), float(layout_world["bm_pos"][1])
    pal_x, pal_y = float(layout_world["pal_pos"][0]), float(layout_world["pal_pos"][1])
    bowl_x, bowl_y = float(layout_world["bowl_pos"][0]), float(layout_world["bowl_pos"][1])
    sp_x, sp_y = float(layout_world["sponge_pos"][0]), float(layout_world["sponge_pos"][1])

    # 1. Drawing board centered cleanly under bookmark at (0.3485, 0.000)
    new_board = """    <body name="drawing_board" pos="0.3485 0.0000 0.0015">
      <geom name="board_slab" type="box" pos="0 0 0" size="0.1300 0.0680 0.0015" material="board_black" contype="0" conaffinity="0"/>
    </body>"""
    xml_txt, n1 = re.subn(r'    <body name="drawing_board".*?</body>', new_board, xml_txt, count=1, flags=re.DOTALL)
    assert n1 == 1

    # 2. Perturbed Bookmark Paper (raised by exact +dz_bm_m = +2.2 mm on a warm walnut/kraft riser shim!)
    # Visual top of bookmark_core sits at exact z = 0.0040 + dz_bm_m (= 0.0062 m for dz=+2.2mm)!
    bm_z_base = 0.0034 + dz_bm_m
    riser_hz = max(0.0004, dz_bm_m * 0.5)
    new_bm = f"""    <body name="bookmark_paper" pos="{bm_x:.5f} {bm_y:.5f} {bm_z_base:.5f}">
      <!-- Visible +2.2 mm calibration riser shim underneath perturbed bookmark -->
      <geom name="bookmark_riser_shim" type="box" pos="0 0 {-0.0004 - riser_hz:.5f}" size="0.0940 0.0340 {riser_hz:.5f}" rgba="0.36 0.24 0.14 1" contype="0" conaffinity="0"/>
      <geom name="bookmark_kraft" type="box" pos="0 0 -0.0003" size="0.0900 0.0300 0.0003" material="kraft_border" contype="0" conaffinity="0"/>
      <geom name="bookmark_core" type="box" pos="0 0 0.0001" quat="0.7071068 0 0 -0.7071068" size="0.02725 0.08650 0.00050" material="live_bookmark_mat" contype="0" conaffinity="0"/>
      <geom name="bookmark_paper_solid" type="box" pos="0 0 -0.0194" quat="0.7071068 0 0 -0.7071068" size="0.04225 0.10150 0.02000" rgba="0 0 0 0" contype="2" conaffinity="2" condim="3" friction="0.042 0.002 0.0005" solref="0.004 1.0" solimp="0.95 0.99 0.0005"/>
      <geom name="paperweight_top" type="box" pos="-0.0920 0.0000 0.0040" size="0.0060 0.0290 0.0036" rgba="0.16 0.10 0.07 1" contype="0" conaffinity="0"/>
      <geom name="paperweight_top_knob" type="cylinder" pos="-0.0920 0.0000 0.0090" size="0.0038 0.0018" rgba="0.82 0.66 0.28 1" contype="0" conaffinity="0"/>
      <geom name="paperweight_bot" type="box" pos="0.0920 0.0000 0.0040" size="0.0060 0.0290 0.0036" rgba="0.16 0.10 0.07 1" contype="0" conaffinity="0"/>
      <geom name="paperweight_bot_knob" type="cylinder" pos="0.0920 0.0000 0.0090" size="0.0038 0.0018" rgba="0.82 0.66 0.28 1" contype="0" conaffinity="0"/>
    </body>"""
    xml_txt, n2 = re.subn(r'    <body name="bookmark_paper".*?</body>', new_bm, xml_txt, count=1, flags=re.DOTALL)
    assert n2 == 1

    # 3. Relocate yellow_sponge, palette_2x6_box, silver_wash_basin, rdk_s600_32g & display bookmarks
    # to EXACT 1:1 PaintingVLAForceEnv desk coordinates (zero collisions!)
    xml_txt = re.sub(
        r'<body name="yellow_sponge" pos="[^"]+" quat="[^"]+">',
        f'<body name="yellow_sponge" pos="{sp_x:.4f} {sp_y:.4f} 0.0000" quat="1 0 0 0">',
        xml_txt, count=1,
    )
    xml_txt = re.sub(
        r'<body name="palette_2x6_box" pos="[^"]+" quat="[^"]+">',
        f'<body name="palette_2x6_box" pos="{pal_x:.4f} {pal_y:.4f} 0.0000" quat="1 0 0 0">',
        xml_txt, count=1,
    )
    xml_txt = re.sub(
        r'<body name="silver_wash_basin" pos="[^"]+">',
        f'<body name="silver_wash_basin" pos="{bowl_x:.4f} {bowl_y:.4f} 0.0000">',
        xml_txt, count=1,
    )
    xml_txt = re.sub(
        r'<body name="rdk_s600_32g" pos="[^"]+" quat="[^"]+">',
        '<body name="rdk_s600_32g" pos="0.4550 -0.2650 0.0000" quat="0.9848078 0 0 -0.1736482">',
        xml_txt, count=1,
    )
    # Tuck display bookmarks neatly on the far -X,-Y corner clear of sponge/basin/palette
    xml_txt = re.sub(r'<body name="display_bookmark_0" pos="[^"]+"', '<body name="display_bookmark_0" pos="0.1450 -0.1600 0.0008"', xml_txt, count=1)
    xml_txt = re.sub(r'<body name="display_bookmark_1" pos="[^"]+"', '<body name="display_bookmark_1" pos="0.1450 -0.2120 0.0008"', xml_txt, count=1)
    xml_txt = re.sub(r'<body name="display_bookmark_2" pos="[^"]+"', '<body name="display_bookmark_2" pos="0.1450 -0.2640 0.0008"', xml_txt, count=1)

    # Calibrate CAD joint servo stiffness for crisp <0.2 mm tracking
    for j_idx, (kp_new, kv_new) in enumerate([
        (2600, 105), (2600, 105), (2100, 85), (2200, 90), (1600, 65), (1400, 55), (1400, 55)
    ], start=1):
        xml_txt = re.sub(
            rf'(<position name="act_j{j_idx}" joint="p7_j{j_idx}" kp=")[0-9.]+(" kv=")[0-9.]+("/>)',
            rf'\g<1>{kp_new}\g<2>{kv_new}\g<3>',
            xml_txt, count=1,
        )

    out_xml = OUT_DIR / "airbot_p7_force_vla_cad_scene.xml"
    out_xml.write_text(xml_txt, encoding="utf-8")
    return out_xml


def sync_rollout_to_cad_and_fluid_npz(report: dict[str, Any], frames_log: list[dict[str, Any]]) -> Path:
    """Drive the 1:1 Factory CAD AIRBOT P7 URDF V5 + 5-Segment Deformable Sable Bristle Chain
    at 500 Hz along the EXACT recorded Force-VLA tip trajectory, stepping real 3D shallow-water
    fluid ripples/vortex ink & viscoelastic sponge indentation, and save `force_vla_isaac_traj.npz`.
    """
    t0 = time.perf_counter()
    dz_bm_m = float(report["perturbation"]["dz_bm_mm"]) / 1000.0
    layout_w = report["layout_world"]
    xml_path = build_force_vla_cad_xml(layout_w, dz_bm_m=dz_bm_m)

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # Import FastVerticalIK from large_landscape
    sys.path.insert(0, str(FORCE_ROOT / "large_landscape"))
    from run_large_landscape_sim import FastVerticalIK

    fast_ik = FastVerticalIK(model)
    q_lo = model.jnt_range[:7, 0] + 0.015
    q_hi = model.jnt_range[:7, 1] - 0.015
    kp_arm = model.actuator_gainprm[:7, 0].copy()
    kv_arm = -model.actuator_biasprm[:7, 2].copy() + model.dof_damping[:7].copy()
    kv_over_kp = kv_arm / np.maximum(kp_arm, 1e-6)

    bowl_pos = np.asarray(layout_w["bowl_pos"], dtype=np.float64)
    sponge_pos = np.asarray(layout_w["sponge_pos"], dtype=np.float64)
    sponge_yaw_deg = 0.0
    bm_pos = np.asarray(layout_w["bm_pos"], dtype=np.float64)
    paper_top_z_cad = 0.0040 + dz_bm_m

    bowl_sim = BowlFluidSimulator(radius=0.0625, water_rest_z=0.035)
    sponge_sim = SpongePhysicsState(size_xyz=(0.070, 0.048, 0.017), sponge_top_z=0.022, tex_size=256)
    _, water_uvs, water_faces, water_counts = bowl_sim.build_water_mesh_topology()
    _, sponge_uvs, sponge_faces, sponge_counts = sponge_sim.build_sponge_mesh_topology()

    def _map_vla_tip_to_cad_xyz(fr: dict[str, Any]) -> np.ndarray:
        raw = fr["tip_xyz"].copy()
        wx, wy, wz = float(raw[0]), float(raw[1]), float(raw[2])
        if fr["in_bm_xy"] and fr["stage_name"] in ("z_calibrate", "skill_b1_align", "skill_a2_sun", "skill_a1_bamboo"):
            # Map exact physical height above paper onto flat raised CAD bookmark plane (zero table sink!)
            h_paper = float(fr["h_above_paper_m"])
            # Smoothly blend to raw wz above 40 mm so air transitions stay continuous
            w_blend = max(0.0, min(1.0, (0.045 - h_paper) / 0.025))
            z_mapped = paper_top_z_cad + h_paper
            wz_out = w_blend * z_mapped + (1.0 - w_blend) * max(wz, paper_top_z_cad + h_paper)
            return np.array([wx, wy, wz_out], dtype=np.float64)
        return raw

    # Initialize CAD robot cleanly at frame 0 target tip pose
    p0_cad = _map_vla_tip_to_cad_xyz(frames_log[0])
    q_ref = fast_ik.solve(p0_cad)
    data.qpos[:7] = q_ref
    data.qpos[7:] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[:7] = q_ref
    mujoco.mj_forward(model, data)

    rec_qpos: list[np.ndarray] = []
    rec_tuft_verts: list[np.ndarray] = []
    rec_tuft_norms: list[np.ndarray] = []
    tuft_faces_ref: np.ndarray | None = None
    tuft_counts_ref: np.ndarray | None = None
    rec_bristle_rgb: list[np.ndarray] = []
    rec_water_verts: list[np.ndarray] = []
    rec_water_norms: list[np.ndarray] = []
    rec_water_rgba: list[np.ndarray] = []
    rec_sponge_verts: list[np.ndarray] = []
    rec_sponge_norms: list[np.ndarray] = []
    rec_sponge_rgb: list[np.ndarray] = []
    rec_canvas_rgb: list[np.ndarray] = []
    rec_phases: list[str] = []

    # Telemetry arrays saved directly inside NPZ for the synchronized Isaac Sim + Force HUD composite!
    rec_fz_meas: list[float] = []
    rec_fz_target: list[float] = []
    rec_dz_adm_mm: list[float] = []
    rec_stage_idx: list[int] = []
    rec_backend: list[str] = []
    rec_note: list[str] = []
    rec_over_press: list[int] = []
    rec_collisions: list[int] = []

    prev_fl_pt: np.ndarray | None = None
    fluid_pigment_load = 0.0
    fluid_rgb = np.array(INK_RGB01["scarlet"], dtype=np.float32)
    cur_wetness = 0.85
    max_wave_mm = 0.0
    max_sponge_dent_mm = 0.0
    n_sub = 16  # 32 ms CAD physics per 15 Hz frame (dt=0.002s, fast & crisp!)

    bm_x_min, bm_x_max = float(bm_pos[0]) - 0.095, float(bm_pos[0]) + 0.095
    bm_y_min, bm_y_max = float(bm_pos[1]) - 0.035, float(bm_pos[1]) + 0.035

    for fi, fr in enumerate(frames_log):
        p_tgt = _map_vla_tip_to_cad_xyz(fr)
        q_target = fast_ik.solve(p_tgt, q_seed=q_ref)
        q0 = q_ref.copy()
        qdot_des = (q_target - q0) / (n_sub * CAD_PHYSICS_DT)

        ink_k = fr["ink_color"]
        if ink_k == "scarlet":
            fluid_rgb = np.array(INK_RGB01["scarlet"], dtype=np.float32)
            fluid_pigment_load = 0.95
        elif ink_k == "sepia":
            fluid_rgb = np.array(INK_RGB01["sepia"], dtype=np.float32)
            fluid_pigment_load = 0.95

        is_wash_stage = (fr["stage_name"] == "wash_and_blot")

        for s_sub in range(n_sub):
            a_s = float(s_sub + 1) / float(n_sub)
            q_interp = (1.0 - a_s) * q0 + a_s * q_target
            cmd = q_interp + 0.95 * kv_over_kp * qdot_des
            data.ctrl[:7] = np.clip(cmd, q_lo, q_hi)
            data.ctrl[7] = 0.0
            data.qfrc_applied[:7] = data.qfrc_bias[:7]
            data.qfrc_applied[7:] = 0.0
            mujoco.mj_step(model, data)

            if is_wash_stage and ((s_sub + 1) % 2 == 0):
                dt_fl = 2.0 * CAD_PHYSICS_DT
                seg_pts, _ = get_bristle_chain_world_state(model, data)
                live_tip = seg_pts[5]
                submerged_belly = 0.30 * seg_pts[2] + 0.70 * seg_pts[5]

                fl_pt = submerged_belly if float(submerged_belly[2]) < bowl_sim.water_rest_z else live_tip
                fl_vel = np.zeros(3) if prev_fl_pt is None else (fl_pt - prev_fl_pt) / dt_fl
                prev_fl_pt = fl_pt.copy()
                fl_res = bowl_sim.step_world(
                    tip_world_xyz=fl_pt, dt=dt_fl, bowl_world_pos=bowl_pos,
                    brush_vel_xyz=fl_vel, pigment_rgb=fluid_rgb,
                    pigment_load=max(fluid_pigment_load, 0.70), brush_radius=0.0038,
                )
                max_wave_mm = max(max_wave_mm, float(fl_res["max_wave_mm"]))
                if fl_res["submerged"]:
                    fluid_pigment_load = float(fl_res["new_pigment_load"])
                    cur_wetness = 1.0

                dist_sp = math.hypot(float(live_tip[0] - sponge_pos[0]), float(live_tip[1] - sponge_pos[1]))
                sp_drive = p_tgt if (dist_sp < 0.048 and float(p_tgt[2]) <= 0.0225) else live_tip
                sp_res = sponge_sim.step_world(
                    tip_world_xyz=sp_drive, dt=dt_fl, sponge_pos_xyz=sponge_pos,
                    sponge_yaw_deg=sponge_yaw_deg, pigment_rgb=fluid_rgb,
                    pigment_load=0.55 if dist_sp < 0.048 else 0.0, brush_wetness=cur_wetness,
                )
                max_sponge_dent_mm = max(max_sponge_dent_mm, float(sp_res["max_depression_mm"]))

        q_ref = q_target

        # Sample deformable 3D brush tuft, fluid mesh, and sponge mesh at end of frame
        seg_pts_f, seg_axes_f = get_bristle_chain_world_state(model, data)
        c_press = float(np.clip(fr["fz_meas"] / 0.85, 0.0, 1.0))
        tv, tn, tf, tc = compute_deformable_tuft_mesh(seg_pts_f, seg_axes_f, contact_pressure=c_press)
        in_bm_v = (
            (tv[:, 0] >= bm_x_min) & (tv[:, 0] <= bm_x_max)
            & (tv[:, 1] >= bm_y_min) & (tv[:, 1] <= bm_y_max)
        )
        if np.any(in_bm_v):
            tv[in_bm_v, 2] = np.maximum(tv[in_bm_v, 2], np.float32(paper_top_z_cad + 0.00008))

        rec_qpos.append(data.qpos.copy().astype(np.float64))
        rec_tuft_verts.append(tv.astype(np.float32))
        rec_tuft_norms.append(tn.astype(np.float32))
        if tuft_faces_ref is None:
            tuft_faces_ref = tf.astype(np.int32)
            tuft_counts_ref = tc.astype(np.int32)

        rec_bristle_rgb.append(np.array(INK_RGB01.get(ink_k, INK_RGB01["clean"]), dtype=np.float32))

        wv, wn = bowl_sim.sample_water_mesh_state()
        w_rgba = bowl_sim.render_water_rgba_texture(256, flip_y=True)
        rec_water_verts.append(wv.astype(np.float32))
        rec_water_norms.append(wn.astype(np.float32))
        rec_water_rgba.append(w_rgba.astype(np.uint8))

        sv, sn = sponge_sim.sample_sponge_mesh_state()
        sp_rgb = sponge_sim.render_sponge_rgb_texture(256, flip_y=True)
        rec_sponge_verts.append(sv.astype(np.float32))
        rec_sponge_norms.append(sn.astype(np.float32))
        rec_sponge_rgb.append(sp_rgb.astype(np.uint8))

        rec_canvas_rgb.append(fr["canvas_u8"])
        rec_phases.append(f"{fr['stage_name']}|{fr['backend']}")
        rec_fz_meas.append(fr["fz_meas"])
        rec_fz_target.append(fr["fz_target"])
        rec_dz_adm_mm.append(fr["dz_adm_mm"])
        rec_stage_idx.append(fr["stage_idx"])
        rec_backend.append(fr["backend"])
        rec_note.append(fr["note"])
        rec_over_press.append(fr["over_press_total"])
        rec_collisions.append(fr["collisions_total"])

    # Pick 5 crisp semantic milestone frames
    n_f = len(frames_log)
    fz_arr = np.asarray(rec_fz_meas, dtype=np.float32)
    w_v_arr = np.asarray(rec_water_verts, dtype=np.float32)
    wave_ptp = np.ptp(w_v_arr[:, :, 2], axis=1)

    c1 = [i for i, fr in enumerate(frames_log) if fr["stage_name"] == "z_calibrate" and fr["fz_meas"] >= 0.06]
    m1 = c1[len(c1) // 2] if c1 else max(0, n_f // 10)

    c2 = [i for i, fr in enumerate(frames_log) if fr["stage_name"] == "skill_a2_sun" and fr["fz_meas"] >= 0.15]
    m2 = c2[len(c2) // 2] if c2 else max(0, n_f // 3)

    c3 = [i for i, fr in enumerate(frames_log) if fr["stage_name"] == "wash_and_blot"]
    m3 = int(max(c3, key=lambda idx: float(wave_ptp[idx]))) if c3 else max(0, n_f // 2)

    c4 = [i for i, fr in enumerate(frames_log) if fr["stage_name"] == "skill_a1_bamboo" and fr["fz_meas"] >= 0.15]
    m4 = c4[len(c4) // 2] if c4 else max(0, (3 * n_f) // 4)

    m5 = n_f - 1

    milestone_names = [
        "1_z_plane_3pt_calib",
        "2_pi05_red_sun_force",
        "3_vortex_wash_and_blot",
        "4_pi05_bamboo_force",
        "5_final_bookmark_masterpiece",
    ]
    milestone_frames = [int(m1), int(m2), int(m3), int(m4), int(m5)]

    assert tuft_faces_ref is not None and tuft_counts_ref is not None
    npz_path = OUT_DIR / "force_vla_isaac_traj.npz"
    np.savez_compressed(
        npz_path,
        qpos=np.asarray(rec_qpos, dtype=np.float64),
        tuft_verts=np.asarray(rec_tuft_verts, dtype=np.float32),
        tuft_norms=np.asarray(rec_tuft_norms, dtype=np.float32),
        tuft_faces=tuft_faces_ref,
        tuft_counts=tuft_counts_ref,
        bristle_rgb=np.asarray(rec_bristle_rgb, dtype=np.float32),
        water_verts=w_v_arr,
        water_norms=np.asarray(rec_water_norms, dtype=np.float32),
        water_uvs=water_uvs.astype(np.float32),
        water_faces=water_faces.astype(np.int32),
        water_counts=water_counts.astype(np.int32),
        water_rgba=np.asarray(rec_water_rgba, dtype=np.uint8),
        sponge_verts=np.asarray(rec_sponge_verts, dtype=np.float32),
        sponge_norms=np.asarray(rec_sponge_norms, dtype=np.float32),
        sponge_uvs=sponge_uvs.astype(np.float32),
        sponge_faces=sponge_faces.astype(np.int32),
        sponge_counts=sponge_counts.astype(np.int32),
        sponge_rgb=np.asarray(rec_sponge_rgb, dtype=np.uint8),
        canvas_rgb=np.asarray(rec_canvas_rgb, dtype=np.uint8),
        phases=np.asarray(rec_phases, dtype=str),
        fz_meas=fz_arr,
        fz_target=np.asarray(rec_fz_target, dtype=np.float32),
        dz_adm_mm=np.asarray(rec_dz_adm_mm, dtype=np.float32),
        stage_idx=np.asarray(rec_stage_idx, dtype=np.int32),
        backend=np.asarray(rec_backend, dtype=str),
        note=np.asarray(rec_note, dtype=str),
        over_press_total=np.asarray(rec_over_press, dtype=np.int32),
        collisions_total=np.asarray(rec_collisions, dtype=np.int32),
        fps=np.array([FPS], dtype=np.int32),
        bowl_pos=bowl_pos,
        sponge_pos=sponge_pos,
        sponge_yaw_deg=np.array([sponge_yaw_deg], dtype=np.float64),
        xml_path=np.array([str(xml_path)], dtype=str),
        milestone_frames=np.asarray(milestone_frames, dtype=np.int32),
        milestone_names=np.asarray(milestone_names, dtype=str),
    )

    print(
        f"[CAD+Fluid Sync DONE] {npz_path} ({npz_path.stat().st_size/1e6:.1f} MB) | "
        f"{n_f} frames @ {FPS}fps | wave_max={max_wave_mm:.2f}mm | sponge_dent={max_sponge_dent_mm:.2f}mm | "
        f"milestones={list(zip(milestone_names, milestone_frames))} | wall={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return npz_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report, frames_log = run_live_chained_rollout()
    sync_rollout_to_cad_and_fluid_npz(report, frames_log)


if __name__ == "__main__":
    main()
