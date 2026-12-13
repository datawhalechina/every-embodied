"""Parallel MuJoCo A+B Painting VLA Dataset Collector (LeRobot format) + Expert Videos & .npz Trajectories."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
VLA_ROOT = _paths.out_root("pi05_visual")

_WORKER_ENV = None


def _init_worker() -> None:
    global _WORKER_ENV
    os.environ["MUJOCO_GL"] = "egl"
    if str(VLA_ROOT) not in sys.path:
        sys.path.insert(0, str(VLA_ROOT))
    from painting_vla_env import PaintingVLAEnv
    _WORKER_ENV = PaintingVLAEnv(obs_size=224, fps=15, seed=os.getpid())


def encode_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 15) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    tmp = out_path.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for fr in frames:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {out_path}")
    tmp.replace(out_path)


def compose_mujoco_frame(hero: np.ndarray, wrist: np.ndarray, canvas_rgb: np.ndarray,
                         title: str, sub: str) -> np.ndarray:
    H, W = hero.shape[:2]
    out = hero.copy()
    ww, wh = 224, 168
    w_res = cv2.resize(wrist, (ww, wh), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (W - ww - 14, 10), (W - 10, 14 + wh), (24, 28, 36), -1)
    out[12:12+wh, W-ww-12:W-12] = w_res
    cw, ch = 82, 260
    c_res = cv2.resize(canvas_rgb, (cw, ch), interpolation=cv2.INTER_AREA)
    y0 = H - ch - 12
    x0 = W - cw - 12
    cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + cw + 2, y0 + ch + 2), (24, 28, 36), -1)
    out[y0:y0+ch, x0:x0+cw] = c_res
    cv2.rectangle(out, (10, 10), (410, 62), (16, 20, 28), -1)
    cv2.putText(out, title, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 246, 255), 1, cv2.LINE_AA)
    cv2.putText(out, sub, (18, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 220, 180), 1, cv2.LINE_AA)
    return out


def collect_worker(args: tuple[str, int, int, bool, str]) -> dict[str, Any]:
    global _WORKER_ENV
    from painting_vla_env import TASKS
    task_key, ep_local_idx, seed, record_showcase, shard_dir_str = args
    shard_dir = Path(shard_dir_str)
    env = _WORKER_ENV

    metrics: dict[str, Any] = {}
    for attempt in range(5):
        s_try = seed + attempt * 10007
        obs = env.reset(task_key, seed=s_try)
        traj = env.generate_expert_trajectory()
        top_imgs, wrist_imgs, states, actions = [], [], [], []
        hi_frames = []
        qpos_hist, bm_pos_hist, bm_quat_hist, pal_pos_hist, pal_quat_hist = [], [], [], [], []
        canvas_snaps = []

        for q_act in traj:
            top_imgs.append(obs["observation.images.top"])
            wrist_imgs.append(obs["observation.images.wrist"])
            states.append(obs["observation.state"])
            actions.append(q_act.astype(np.float32))

            if record_showcase:
                hero, wrist = env.render_hi_res(640, 480)
                c_rgb = env.ctrl.canvas.rgb_u8()
                p = env.perturbation
                sub = f"BM({p['dx_bm_mm']:+.1f},{p['dy_bm_mm']:+.1f}mm,{p['dyaw_bm_deg']:+.1f}d) PAL({p['dx_pal_mm']:+.1f},{p['dy_pal_mm']:+.1f}mm)"
                hi_frames.append(compose_mujoco_frame(
                    hero, wrist, c_rgb, f"MuJoCo Expert | {TASKS[task_key]['prompt']}", sub
                ))
                qpos_hist.append(env.data.qpos.copy())
                bm_pos_hist.append(env.model.body_pos[env.bm_body_id].copy())
                bm_quat_hist.append(env.model.body_quat[env.bm_body_id].copy())
                pal_pos_hist.append(env.model.body_pos[env.pal_body_id].copy())
                pal_quat_hist.append(env.model.body_quat[env.pal_body_id].copy())
                canvas_snaps.append(cv2.resize(c_rgb, (256, 512), interpolation=cv2.INTER_AREA))

            obs, _ = env.step(q_act)

        metrics = env.evaluate_episode()
        if metrics["success"]:
            shard_path = shard_dir / f"{task_key}_{ep_local_idx:04d}.npz"
            np.savez(
                shard_path,
                top=np.stack(top_imgs, axis=0),
                wrist=np.stack(wrist_imgs, axis=0),
                state=np.stack(states, axis=0),
                action=np.stack(actions, axis=0),
                task=TASKS[task_key]["prompt"],
                task_key=task_key,
            )
            if record_showcase:
                vid_path = VLA_ROOT / "videos" / "mujoco_expert" / f"expert_{task_key}.mp4"
                encode_mp4(hi_frames, vid_path, fps=15)
                traj_path = VLA_ROOT / "trajectories" / "expert" / f"expert_{task_key}.npz"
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
                )
            return {"ok": True, "shard": str(shard_path), "frames": len(actions), "metrics": metrics}
    return {"ok": False, "task_key": task_key, "ep_local_idx": ep_local_idx, "metrics": metrics}


def main() -> None:
    from painting_vla_env import TASKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-per-task", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dataset-dir", type=str, default=str(VLA_ROOT / "datasets" / "p7_painting_ab_v1"))
    args = ap.parse_args()

    t0 = time.time()
    shard_dir = VLA_ROOT / "tmp_shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    seed_base = 20261205
    for t_idx, tk in enumerate(TASKS.keys()):
        for ep_i in range(args.episodes_per_task):
            seed = seed_base + t_idx * 1000 + ep_i
            jobs.append((tk, ep_i, seed, ep_i == 0, str(shard_dir)))

    print(f"[collect] Launching {len(jobs)} episodes across {args.workers} spawn workers...", flush=True)
    ctx = multiprocessing.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init_worker) as ex:
        futs = [ex.submit(collect_worker, j) for j in jobs]
        for done_i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            if done_i % 20 == 0 or done_i == len(jobs):
                ok_cnt = sum(1 for x in results if x["ok"])
                print(f"[collect] {done_i}/{len(jobs)} done | ok={ok_cnt} | elapsed={time.time()-t0:.1f}s", flush=True)

    ok_res = sorted([r for r in results if r["ok"]], key=lambda x: x["shard"])
    print(f"[collect] Writing {len(ok_res)} episodes to LeRobotDataset at {args.dataset_dir}...", flush=True)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds_root = Path(args.dataset_dir)
    if ds_root.exists():
        shutil.rmtree(ds_root)

    features = {
        "observation.images.top": {"dtype": "video", "shape": (224, 224, 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (224, 224, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (7,), "names": ["j1", "j2", "j3", "j4", "j5", "j6", "j7"]},
        "action": {"dtype": "float32", "shape": (7,), "names": ["j1", "j2", "j3", "j4", "j5", "j6", "j7"]},
    }

    ds = LeRobotDataset.create(
        repo_id="ddc/p7_painting_ab_v1",
        fps=15,
        features=features,
        root=ds_root,
        robot_type="airbot_p7_g2p",
        use_videos=True,
        image_writer_threads=8,
    )

    total_frames = 0
    per_task_stats: dict[str, list[dict[str, Any]]] = {tk: [] for tk in TASKS}
    for idx, r in enumerate(ok_res):
        z = np.load(r["shard"], allow_pickle=True)
        top, wrist, state, action = z["top"], z["wrist"], z["state"], z["action"]
        task_str, tk = str(z["task"]), str(z["task_key"])
        for i in range(len(action)):
            ds.add_frame({
                "observation.images.top": top[i],
                "observation.images.wrist": wrist[i],
                "observation.state": state[i],
                "action": action[i],
                "task": task_str,
            })
        ds.save_episode()
        total_frames += len(action)
        per_task_stats[tk].append(r["metrics"])
        if (idx + 1) % 20 == 0 or (idx + 1) == len(ok_res):
            print(f"[lerobot] saved {idx+1}/{len(ok_res)} episodes ({total_frames} frames) | {time.time()-t0:.1f}s", flush=True)

    ds.finalize()
    shutil.rmtree(shard_dir, ignore_errors=True)

    report = {
        "dataset_dir": str(ds_root),
        "repo_id": "ddc/p7_painting_ab_v1",
        "fps": 15,
        "total_episodes": len(ok_res),
        "total_frames": total_frames,
        "elapsed_s": round(time.time() - t0, 1),
        "per_task": {},
    }
    for tk, ms in per_task_stats.items():
        report["per_task"][tk] = {
            "prompt": TASKS[tk]["prompt"],
            "episodes": len(ms),
            "success_rate": round(sum(1 for m in ms if m["success"]) / max(1, len(ms)) * 100.0, 2),
        }
        if tk in ("skill_a1_bamboo", "skill_a2_sun"):
            report["per_task"][tk]["mean_err_mm"] = round(float(np.mean([m["mean_err_mm"] for m in ms])), 2)
            report["per_task"][tk]["mean_coverage_pct"] = round(float(np.mean([m["coverage_pct"] for m in ms])), 1)
        elif tk == "skill_b1_align":
            report["per_task"][tk]["mean_xy_err_mm"] = round(float(np.mean([m["final_xy_err_mm"] for m in ms])), 2)
            report["per_task"][tk]["mean_z_err_mm"] = round(float(np.mean([m["final_z_err_mm"] for m in ms])), 2)
        elif tk == "skill_b2_dip":
            report["per_task"][tk]["mean_dip_xy_mm"] = round(float(np.mean([m["dip_min_xy_mm"] for m in ms])), 2)

    rep_dir = VLA_ROOT / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "dataset_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[collect] DONE!", json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
