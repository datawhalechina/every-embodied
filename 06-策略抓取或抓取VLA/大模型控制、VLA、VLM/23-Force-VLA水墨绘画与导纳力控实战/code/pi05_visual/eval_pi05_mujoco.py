"""Closed-loop MuJoCo evaluator for fine-tuned pi0.5 on AIRBOT P7 A+B Painting Skills.

Compares:
  1. Open-Loop Nominal Replay Baseline (fixed unperturbed trajectory on perturbed bookmark/palette)
  2. pi0.5 Visual-Language-Action Closed-Loop Policy (top + wrist RGB + 7-DoF state + language prompt)

Saves:
  - Compact JSON + Markdown report in /data/Data14TB2/ddc_painting_vla/reports/
  - MuJoCo closed-loop showcase MP4 videos in /data/Data14TB2/ddc_painting_vla/videos/mujoco_pi05/
  - Exact .npz trajectories + live canvas textures for Isaac Sim 5.1 RTX high-fidelity rendering!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
VLA_ROOT = _paths.out_root("pi05_visual")

from painting_vla_env import PaintingVLAEnv, TASKS


def encode_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 15) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    tmp = out_path.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for fr in frames:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {out_path}")
    tmp.replace(out_path)


def compose_eval_frame(hero: np.ndarray, wrist: np.ndarray, canvas_rgb: np.ndarray,
                       title: str, sub: str, step_i: int, total_steps: int) -> np.ndarray:
    H, W = hero.shape[:2]
    out = hero.copy()
    ww, wh = 224, 168
    w_res = cv2.resize(wrist, (ww, wh), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (W - ww - 14, 10), (W - 10, 14 + wh), (20, 26, 36), -1)
    out[12:12+wh, W-ww-12:W-12] = w_res
    cw, ch = 82, 260
    c_res = cv2.resize(canvas_rgb, (cw, ch), interpolation=cv2.INTER_AREA)
    y0, x0 = H - ch - 12, W - cw - 12
    cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + cw + 2, y0 + ch + 2), (20, 26, 36), -1)
    out[y0:y0+ch, x0:x0+cw] = c_res
    cv2.rectangle(out, (10, 10), (412, 74), (14, 20, 30), -1)
    cv2.putText(out, title, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 248, 255), 1, cv2.LINE_AA)
    cv2.putText(out, sub, (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 230, 185), 1, cv2.LINE_AA)
    cv2.putText(out, f"Step {step_i:03d}/{total_steps:03d} | 15 Hz Closed-Loop", (18, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.37, (175, 205, 245), 1, cv2.LINE_AA)
    return out


def eval_open_loop_baseline(env: PaintingVLAEnv, task_key: str, seeds: list[int]) -> list[dict[str, Any]]:
    # Generate nominal unperturbed trajectory once
    env.reset(task_key, seed=0, perturbation={})
    nominal_traj = env.generate_expert_trajectory()
    results = []
    for s in seeds:
        env.reset(task_key, seed=s)
        for q in nominal_traj:
            env.step(q)
        results.append(env.evaluate_episode())
    return results


def eval_pi05_task(
    env: PaintingVLAEnv,
    policy: Any,
    preprocessor: Any,
    postprocessor: Any,
    task_key: str,
    seeds: list[int],
    record_tag: str,
) -> list[dict[str, Any]]:
    max_steps = int(TASKS[task_key]["max_steps"]) + 10
    results = []
    for idx, s in enumerate(seeds):
        obs = env.reset(task_key, seed=s)
        policy.reset()
        record_this = (idx == 0)
        hi_frames, qpos_hist, bm_pos_hist, bm_quat_hist, pal_pos_hist, pal_quat_hist, canvas_snaps = [], [], [], [], [], [], []
        infer_ms = []

        for step_i in range(max_steps):
            if record_this:
                hero, wrist = env.render_hi_res(640, 480)
                c_rgb = env.ctrl.canvas.rgb_u8()
                p = env.perturbation
                sub = f"BM({p['dx_bm_mm']:+.1f},{p['dy_bm_mm']:+.1f}mm,{p['dyaw_bm_deg']:+.1f}d) PAL({p['dx_pal_mm']:+.1f},{p['dy_pal_mm']:+.1f}mm)"
                hi_frames.append(compose_eval_frame(
                    hero, wrist, c_rgb, f"pi0.5 VLA | {TASKS[task_key]['prompt']}", sub, step_i, max_steps
                ))
                qpos_hist.append(env.data.qpos.copy())
                bm_pos_hist.append(env.model.body_pos[env.bm_body_id].copy())
                bm_quat_hist.append(env.model.body_quat[env.bm_body_id].copy())
                pal_pos_hist.append(env.model.body_pos[env.pal_body_id].copy())
                pal_quat_hist.append(env.model.body_quat[env.pal_body_id].copy())
                canvas_snaps.append(cv2.resize(c_rgb, (256, 512), interpolation=cv2.INTER_AREA))

            t0 = time.perf_counter()
            frame_in = {
                "observation.images.top": torch.from_numpy(obs["observation.images.top"]).permute(2, 0, 1).float() / 255.0,
                "observation.images.wrist": torch.from_numpy(obs["observation.images.wrist"]).permute(2, 0, 1).float() / 255.0,
                "observation.state": torch.from_numpy(obs["observation.state"]).float(),
                "task": obs["task"],
            }
            batch = preprocessor(frame_in)
            with torch.inference_mode():
                action = policy.select_action(batch)
            action = postprocessor(action)
            act_np = action.squeeze(0).detach().cpu().numpy()
            infer_ms.append((time.perf_counter() - t0) * 1000.0)

            obs, _ = env.step(act_np)

        m = env.evaluate_episode()
        m["mean_step_ms"] = round(float(np.mean(infer_ms)), 2)
        results.append(m)

        if record_this:
            vid_path = VLA_ROOT / "videos" / f"mujoco_{record_tag}" / f"{record_tag}_{task_key}.mp4"
            encode_mp4(hi_frames, vid_path, fps=15)
            traj_path = VLA_ROOT / "trajectories" / record_tag / f"{record_tag}_{task_key}.npz"
            traj_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                traj_path,
                qpos=np.asarray(qpos_hist, dtype=np.float32),
                bm_pos=np.asarray(bm_pos_hist, dtype=np.float32),
                bm_quat=np.asarray(bm_quat_hist, dtype=np.float32),
                pal_pos=np.asarray(pal_pos_hist, dtype=np.float32),
                pal_quat=np.asarray(pal_quat_hist, dtype=np.float32),
                canvas_rgb=np.asarray(canvas_snaps, dtype=np.uint8),
                task_key=task_key,
                prompt=TASKS[task_key]["prompt"],
                perturbation_json=json.dumps(env.perturbation),
                eval_metrics_json=json.dumps(m),
            )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--tag", type=str, default="pi05_eval")
    ap.add_argument("--episodes-per-task", type=int, default=5)
    ap.add_argument("--seed-base", type=int, default=90000)
    ap.add_argument("--n-action-steps", type=int, default=10)
    args = ap.parse_args()

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    ckpt = Path(args.checkpoint)
    print(f"[eval] Loading pi0.5 checkpoint: {ckpt}", flush=True)
    policy = PI05Policy.from_pretrained(str(ckpt))
    policy.config.n_action_steps = int(args.n_action_steps)
    policy.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device)
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=str(ckpt),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    env = PaintingVLAEnv(obs_size=224, fps=15, seed=args.seed_base)
    report: dict[str, Any] = {
        "checkpoint": str(ckpt),
        "tag": args.tag,
        "episodes_per_task": args.episodes_per_task,
        "tasks": {},
    }

    ol_all, vla_all = [], []
    for t_idx, tk in enumerate(TASKS.keys()):
        seeds = [args.seed_base + t_idx * 100 + i for i in range(args.episodes_per_task)]
        ol_res = eval_open_loop_baseline(env, tk, seeds)
        vla_res = eval_pi05_task(env, policy, preprocessor, postprocessor, tk, seeds, args.tag)
        ol_sr = sum(1 for r in ol_res if r["success"]) / len(ol_res) * 100.0
        vla_sr = sum(1 for r in vla_res if r["success"]) / len(vla_res) * 100.0
        ol_all.extend(ol_res)
        vla_all.extend(vla_res)

        task_summary: dict[str, Any] = {
            "prompt": TASKS[tk]["prompt"],
            "open_loop_sr_pct": round(ol_sr, 1),
            "pi05_sr_pct": round(vla_sr, 1),
            "pi05_mean_step_ms": round(float(np.mean([r["mean_step_ms"] for r in vla_res])), 2),
            "open_loop_episodes": ol_res,
            "pi05_episodes": vla_res,
        }
        report["tasks"][tk] = task_summary
        print(f"[eval] {tk}: Open-Loop SR={ol_sr:.1f}% | pi0.5 SR={vla_sr:.1f}%", flush=True)

    report["overall_open_loop_sr_pct"] = round(sum(1 for r in ol_all if r["success"]) / len(ol_all) * 100.0, 1)
    report["overall_pi05_sr_pct"] = round(sum(1 for r in vla_all if r["success"]) / len(vla_all) * 100.0, 1)

    rep_dir = VLA_ROOT / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_json = rep_dir / f"eval_{args.tag}.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] Saved {out_json} | Overall Open-Loop={report['overall_open_loop_sr_pct']}% vs pi0.5={report['overall_pi05_sr_pct']}%", flush=True)


if __name__ == "__main__":
    main()
