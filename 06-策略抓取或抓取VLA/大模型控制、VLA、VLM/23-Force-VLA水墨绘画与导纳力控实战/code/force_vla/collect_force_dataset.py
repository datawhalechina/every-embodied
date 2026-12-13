"""Parallel MuJoCo Force-Aware A+B Painting VLA Dataset Collector (LeRobot v3 format).

Collects 14-D observation.state [q(7), wrench(6), contact_flag(1)] and 8-D action [q(7), fz_target(1)]
with randomized bookmark XY/Yaw + Z-height perturbations (dz_bm in [-3.0, +3.0] mm) and palette perturbations.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
FORCE_ROOT = _paths.out_root("force_vla")

_WORKER_ENV = None


def _init_worker() -> None:
    global _WORKER_ENV
    os.environ["MUJOCO_GL"] = "egl"
    if str(FORCE_ROOT) not in sys.path:
        sys.path.insert(0, str(FORCE_ROOT))
    from painting_vla_force_env import PaintingVLAForceEnv
    _WORKER_ENV = PaintingVLAForceEnv(obs_size=224, fps=15, seed=os.getpid(), enable_admittance=True)


def collect_worker(args: tuple[str, int, int, str]) -> dict[str, Any]:
    global _WORKER_ENV
    from painting_vla_force_env import TASKS
    task_key, ep_local_idx, seed, shard_dir_str = args
    shard_dir = Path(shard_dir_str)
    env = _WORKER_ENV

    metrics: dict[str, Any] = {}
    for attempt in range(5):
        s_try = seed + attempt * 10007
        obs = env.reset(task_key, seed=s_try)
        traj = env.generate_expert_trajectory()
        top_imgs, wrist_imgs, states, actions = [], [], [], []

        for act_8d in traj:
            top_imgs.append(obs["observation.images.top"])
            wrist_imgs.append(obs["observation.images.wrist"])
            states.append(obs["observation.state"])
            actions.append(act_8d.astype(np.float32))
            obs, _ = env.step(act_8d)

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
            return {"ok": True, "shard": str(shard_path), "frames": len(actions), "metrics": metrics}
    return {"ok": False, "task_key": task_key, "ep_local_idx": ep_local_idx, "metrics": metrics}


def main() -> None:
    from painting_vla_force_env import ACTION_NAMES, STATE_NAMES, TASKS

    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-per-task", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dataset-dir", type=str, default=str(FORCE_ROOT / "datasets" / "p7_painting_force_v1"))
    args = ap.parse_args()

    t0 = time.time()
    shard_dir = FORCE_ROOT / "tmp_shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    seed_base = 20261211
    for t_idx, tk in enumerate(TASKS.keys()):
        for ep_i in range(args.episodes_per_task):
            seed = seed_base + t_idx * 1000 + ep_i
            jobs.append((tk, ep_i, seed, str(shard_dir)))

    print(f"[collect-force] Launching {len(jobs)} episodes across {args.workers} spawn workers...", flush=True)
    ctx = multiprocessing.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init_worker) as ex:
        futs = [ex.submit(collect_worker, j) for j in jobs]
        for done_i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            if done_i % 25 == 0 or done_i == len(jobs):
                ok_cnt = sum(1 for x in results if x["ok"])
                print(f"[collect-force] {done_i}/{len(jobs)} done | ok={ok_cnt} | elapsed={time.time()-t0:.1f}s", flush=True)

    ok_res = sorted([r for r in results if r["ok"]], key=lambda x: x["shard"])
    print(f"[collect-force] Writing {len(ok_res)} episodes to LeRobotDataset at {args.dataset_dir}...", flush=True)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds_root = Path(args.dataset_dir)
    if ds_root.exists():
        shutil.rmtree(ds_root)

    features = {
        "observation.images.top": {"dtype": "video", "shape": (224, 224, 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (224, 224, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (14,), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (8,), "names": ACTION_NAMES},
    }

    ds = LeRobotDataset.create(
        repo_id="ddc/p7_painting_force_v1",
        fps=15,
        features=features,
        root=ds_root,
        robot_type="airbot_p7_g2p_ft6",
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
        if (idx + 1) % 25 == 0 or (idx + 1) == len(ok_res):
            print(f"[lerobot-force] saved {idx+1}/{len(ok_res)} episodes ({total_frames} frames) | {time.time()-t0:.1f}s", flush=True)

    ds.finalize()
    shutil.rmtree(shard_dir, ignore_errors=True)

    # Verify meta/info.json shapes
    info_path = ds_root / "meta" / "info.json"
    info_data = json.loads(info_path.read_text(encoding="utf-8"))
    st_shape = info_data["features"]["observation.state"]["shape"]
    act_shape = info_data["features"]["action"]["shape"]
    assert list(st_shape) == [14], f"Expected state shape [14], got {st_shape}"
    assert list(act_shape) == [8], f"Expected action shape [8], got {act_shape}"
    print(f"[verify] meta/info.json verified: state={st_shape}, action={act_shape}", flush=True)

    report = {
        "dataset_dir": str(ds_root),
        "repo_id": "ddc/p7_painting_force_v1",
        "fps": 15,
        "state_shape": st_shape,
        "action_shape": act_shape,
        "total_episodes": len(ok_res),
        "total_frames": total_frames,
        "elapsed_s": round(time.time() - t0, 1),
        "per_task": {},
    }
    for tk, ms in per_task_stats.items():
        entry: dict[str, Any] = {
            "prompt": TASKS[tk]["prompt"],
            "episodes": len(ms),
            "success_rate": round(sum(1 for m in ms if m["success"]) / max(1, len(ms)) * 100.0, 2),
            "mean_fz_N": round(float(np.mean([m["mean_fz_N"] for m in ms])), 3),
            "max_fz_N": round(float(np.max([m["max_fz_N"] for m in ms])), 3),
            "over_press_episodes": sum(1 for m in ms if m.get("over_press_episode", False)),
        }
        if tk in ("skill_a1_bamboo", "skill_a2_sun"):
            entry["mean_err_mm"] = round(float(np.mean([m["mean_err_mm"] for m in ms])), 2)
            entry["mean_coverage_pct"] = round(float(np.mean([m["coverage_pct"] for m in ms])), 1)
        elif tk == "skill_b1_align":
            entry["mean_xy_err_mm"] = round(float(np.mean([m["final_xy_err_mm"] for m in ms])), 2)
            entry["mean_z_err_mm"] = round(float(np.mean([m["final_z_err_mm"] for m in ms])), 2)
        elif tk == "skill_b2_dip":
            entry["mean_dip_xy_mm"] = round(float(np.mean([m["dip_min_xy_mm"] for m in ms])), 2)
        report["per_task"][tk] = entry

    rep_dir = FORCE_ROOT / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "dataset_force_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[collect-force] DONE!", json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

