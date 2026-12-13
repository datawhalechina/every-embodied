# 3-Layer Full-Bookmark Force-VLA Pipeline (`ddc_painting_vla_force`)

End-to-end hierarchical watercolor bookmark painting system for **AIRBOT P7 + G2P 6-Axis F/T Sensor + RDK S600**, combining LLM task planning, 14-D force-aware $\pi_{0.5}$ visuomotor control, 3-point F/T Z-plane calibration, and 500 Hz Z-admittance compliance.

## Architecture (3 Layers)

| Layer | Module | Rate | Responsibility |
|---|---|---|---|
| **Layer 1: Task Planner** | `llm_bookmark_planner.py` | Per bookmark | Converts a theme (e.g., `"行路 · 映日墨竹"`) into an ordered JSON subtask plan (`z_calibrate → skill_b1_align → skill_b2_dip(scarlet) → skill_a2_sun → wash_and_blot → skill_b2_dip(sepia) → skill_a1_bamboo`) with target ink colors, nominal force profiles, and completion criteria. Supports deterministic offline planning (default) and optional OpenAI API (`--use-llm`). |
| **Layer 2: Force-Aware VLA Policy** | `pi05_force_policy_server.py` + `full_bookmark_orchestrator.py` | 15 Hz | Consumes dual RGB (`venue_overview` + `gemini_336l_wrist`) + 14-D state `[j1..j7, fx, fy, fz, tx, ty, tz, contact_flag]` + language prompt, and outputs 8-D `[q_target(7), fz_target(1)]`. Supports `--mode expert_force` (0 VRAM verification) and `--mode pi05_server` (live $\pi_{0.5}$ HTTP server). |
| **Layer 3: Z-Calibration + 500 Hz Admittance** | `z_plane_calibration.py` + `painting_vla_force_env.py` | 500 Hz | Probes 3 bookmark corners via 6-axis F/T touch-off (`fz >= 0.08 N`), compensates bristle elastic deflection, fits $z_{\text{nom}}(x, y) = z_0 + a_x(x - x_0) + a_y(y - y_0)$, and runs a 500 Hz asymmetric-damping Z-admittance inner loop tracking `fz_target` with zero over-press under unseen Z shifts. |

## Quick Start

### 1. CPU-Only End-to-End Verification (`0 MiB VRAM`)
```bash
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa \
/data/Data14TB/envs/every-embodied-omy-pi05-061/bin/python \
  /data/Data14TB2/ddc_painting_vla_force/full_bookmark_orchestrator.py \
  --mode expert_force \
  --dz-bm-mm 2.2 --dx-bm-mm 4.0 --dy-bm-mm -3.0
```
Outputs:
- `reports/full_bookmark_orchestrator_report.json` (per-stage force, accuracy, and success metrics)
- `reports/z_plane_calibration.json` (AIRBOT P7 compatible Z-plane calibration)
- `reports/full_bookmark_3layer_demo.mp4` (4-panel HUD video: Top Cam + Wrist Cam + Live Canvas + Force/Admittance Telemetry)

### 2. Full Live $\pi_{0.5}$ Force-VLA Rollout (Once `004000` Checkpoint is Ready)
```bash
bash /data/Data14TB2/ddc_painting_vla_force/run_full_bookmark_pi05_demo.sh
```

## Real-Robot AIRBOT P7 + G2P Hookup

1. **6-Axis F/T Sensor Stream**: Stream wrist/G2P wrench `[fx, fy, fz, tx, ty, tz]` (canonical frame: $+Z$ upward normal to paper) at 500 Hz and compute `contact_flag = 1.0 if fz > 0.04 else 0.0`.
2. **3-Point Touch-Off Calibration**: Run `z_plane_calibration.py` on the physical bookmark; the output `z_plane_calibration.json` writes `paper_top_z`, `slope_dz_dx`, and `slope_dz_dy` directly compatible with `P7VenuePaintingController.save_calibration()` / `_apply_calibration_dict()`.
3. **15 Hz Policy + 500 Hz Admittance Split**:
   - Run `pi05_force_policy_server.py` on the workstation GPU (port `18081`).
   - On the AIRBOT P7 / RDK S600 controller, send 15 Hz `/infer` requests with top/wrist JPEG + 14-D `[joints(7), wrench(6), contact(1)]` + active Layer-1 subtask prompt.
   - Feed `[q_target(7), fz_target(1)]` into the local 500 Hz Z-admittance inner loop (`dz_adm += (dt / d_eff) * (fz_meas - fz_target - K_z * dz_adm)` clamped to `[-4.5, +6.0] mm`) before sending joint targets to the P7 servo driver.
