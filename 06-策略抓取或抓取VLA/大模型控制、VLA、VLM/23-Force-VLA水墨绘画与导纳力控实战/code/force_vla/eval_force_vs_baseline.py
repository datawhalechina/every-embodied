"""Paired Closed-Loop Evaluation: Force-Aware pi0.5 (14-D State, 8-D Action, 500 Hz Z-Admittance)
vs Position-Only Baseline pi0.5 (7-D State, 7-D Action, No Force Feedback)
under Unseen Paper Z-Height (dz_bm in [-3.0, +3.0] mm) + XY/Yaw Perturbations.

Saves:
  - JSON report: /data/Data14TB2/ddc_painting_vla_force/reports/eval_force_vs_baseline.json
  - Comparison plot: /data/Data14TB2/ddc_painting_vla_force/reports/force_vs_baseline_comparison.png
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
FORCE_ROOT = _paths.out_root("force_vla")

from painting_vla_force_env import PaintingVLAForceEnv, TASKS


def _build_paired_perturbations(seeds: list[int]) -> list[dict[str, float]]:
    # Stratified dz_bm across [-2.8, +2.8] mm so every skill tests strong negative, nominal, and strong positive Z shifts
    dz_grid = np.linspace(-2.8, 2.8, len(seeds))
    perturbs = []
    for s, dz_mm in zip(seeds, dz_grid):
        rng = np.random.default_rng(s)
        perturbs.append({
            "dx_bm_mm": round(float(rng.uniform(-12.0, 12.0)), 2),
            "dy_bm_mm": round(float(rng.uniform(-10.0, 10.0)), 2),
            "dyaw_bm_deg": round(float(rng.uniform(-4.0, 4.0)), 2),
            "dz_bm_mm": round(float(dz_mm), 2),
            "dx_pal_mm": round(float(rng.uniform(-14.0, 14.0)), 2),
            "dy_pal_mm": round(float(rng.uniform(-14.0, 14.0)), 2),
            "dyaw_pal_deg": round(float(rng.uniform(-4.5, 4.5)), 2),
        })
    return perturbs


def _load_pi05(ckpt_path: str, n_action_steps: int, device: torch.device):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    policy = PI05Policy.from_pretrained(str(ckpt_path))
    policy.config.n_action_steps = int(n_action_steps)
    policy.eval()
    policy.to(device)
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(ckpt_path),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, pre, post


def _run_model_eval(
    ckpt_path: str,
    mode: str,
    task_seeds: dict[str, list[int]],
    task_perturbs: dict[str, list[dict[str, float]]],
    n_action_steps: int,
    device: torch.device,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Evaluate a policy across all tasks. mode in {'baseline_7d', 'force_14d'}."""
    is_force = (mode == "force_14d")
    print(f"[eval] Loading {mode} checkpoint: {ckpt_path}", flush=True)
    policy, pre, post = _load_pi05(ckpt_path, n_action_steps, device)
    env = PaintingVLAForceEnv(obs_size=224, fps=15, seed=0, enable_admittance=is_force)

    per_task: dict[str, list[dict[str, Any]]] = {}
    traces: dict[str, Any] = {}

    for tk in TASKS.keys():
        ep_results = []
        max_steps = TASKS[tk]["max_steps"]
        for ep_i, (s, pert) in enumerate(zip(task_seeds[tk], task_perturbs[tk])):
            obs = env.reset(tk, seed=s, perturbation=pert)
            policy.reset()
            infer_ms = []
            for _ in range(max_steps):
                t0 = time.perf_counter()
                st_np = obs["observation.state"] if is_force else obs["observation.state_7d"]
                frame_in = {
                    "observation.images.top": torch.from_numpy(obs["observation.images.top"]).permute(2, 0, 1).float() / 255.0,
                    "observation.images.wrist": torch.from_numpy(obs["observation.images.wrist"]).permute(2, 0, 1).float() / 255.0,
                    "observation.state": torch.from_numpy(st_np).float(),
                    "task": obs["task"],
                }
                batch = pre(frame_in)
                with torch.inference_mode():
                    action = policy.select_action(batch)
                action = post(action)
                act_np = action.squeeze(0).detach().cpu().numpy()
                infer_ms.append((time.perf_counter() - t0) * 1000.0)
                obs, _ = env.step(act_np)

            m = env.evaluate_episode()
            m["seed"] = int(s)
            m["mean_step_ms"] = round(float(np.mean(infer_ms)), 2)
            ep_results.append(m)

            # Save Fz trace for bamboo at extreme dz_bm (+2.8 mm and -2.8 mm) for plotting
            if tk == "skill_a1_bamboo" and ep_i in (0, len(task_seeds[tk]) - 1):
                key = f"{tk}_dz{pert['dz_bm_mm']:+.1f}mm"
                traces[key] = {
                    "dz_bm_mm": pert["dz_bm_mm"],
                    "fz_meas": [round(float(x), 4) for x in env.all_fz_hist],
                    "fz_target": [round(float(x), 4) for x in env.fz_target_hist],
                    "dz_adm_mm": [round(float(x), 3) for x in env.dz_adm_mm_hist],
                }

        per_task[tk] = ep_results
        sr = sum(1 for r in ep_results if r["success"]) / len(ep_results) * 100.0
        gsr = sum(1 for r in ep_results if r["geom_success"]) / len(ep_results) * 100.0
        op = sum(1 for r in ep_results if r.get("over_press_episode", False)) / len(ep_results) * 100.0
        am = sum(1 for r in ep_results if r.get("air_miss_episode", False)) / len(ep_results) * 100.0
        max_fz = float(np.max([r["max_fz_N"] for r in ep_results]))
        print(
            f"[eval:{mode:11s}] {tk:15s} | SR={sr:5.1f}% (Geom={gsr:5.1f}%) | "
            f"OverPress={op:5.1f}% AirMiss={am:5.1f}% | MaxFz={max_fz:.2f}N",
            flush=True,
        )

    del policy, pre, post
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return per_task, traces


def _summarize_task(eps: list[dict[str, Any]], tk: str) -> dict[str, Any]:
    n = max(1, len(eps))
    out: dict[str, Any] = {
        "episodes": len(eps),
        "success_rate_pct": round(sum(1 for r in eps if r["success"]) / n * 100.0, 1),
        "geom_success_rate_pct": round(sum(1 for r in eps if r["geom_success"]) / n * 100.0, 1),
        "air_miss_rate_pct": round(sum(1 for r in eps if r.get("air_miss_episode", False)) / n * 100.0, 1),
        "over_press_rate_pct": round(sum(1 for r in eps if r.get("over_press_episode", False)) / n * 100.0, 1),
        "mean_fz_N": round(float(np.mean([r["mean_fz_N"] for r in eps])), 3),
        "max_fz_N": round(float(np.max([r["max_fz_N"] for r in eps])), 3),
        "mean_step_ms": round(float(np.mean([r["mean_step_ms"] for r in eps])), 2),
    }
    if tk in ("skill_a1_bamboo", "skill_a2_sun"):
        out["mean_err_mm"] = round(float(np.mean([r["mean_err_mm"] for r in eps])), 2)
        out["mean_coverage_pct"] = round(float(np.mean([r["coverage_pct"] for r in eps])), 1)
    elif tk == "skill_b1_align":
        out["mean_xy_err_mm"] = round(float(np.mean([r["final_xy_err_mm"] for r in eps])), 2)
        out["mean_z_err_mm"] = round(float(np.mean([r["final_z_err_mm"] for r in eps])), 2)
    elif tk == "skill_b2_dip":
        out["mean_dip_xy_mm"] = round(float(np.mean([r["dip_min_xy_mm"] for r in eps])), 2)
    return out


def _make_comparison_plot(report: dict[str, Any], base_traces: dict[str, Any], force_traces: dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = list(TASKS.keys())
    labels = ["A1 Bamboo", "A2 Sun", "B1 Align", "B2 Dip", "Overall"]

    b_sr = [report["tasks"][t]["baseline"]["success_rate_pct"] for t in tasks] + [report["overall"]["baseline"]["success_rate_pct"]]
    f_sr = [report["tasks"][t]["force_aware"]["success_rate_pct"] for t in tasks] + [report["overall"]["force_aware"]["success_rate_pct"]]

    b_fz_max = [report["tasks"][t]["baseline"]["max_fz_N"] for t in tasks]
    f_fz_max = [report["tasks"][t]["force_aware"]["max_fz_N"] for t in tasks]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)
    x = np.arange(len(labels))
    w = 0.36

    # Panel 1: Success Rate under Unseen dz_bm in [-2.8, +2.8] mm
    ax = axes[0]
    ax.bar(x - w / 2, b_sr, w, label="Baseline pi0.5 (7-D Pos-Only)", color="#d95f5f")
    ax.bar(x + w / 2, f_sr, w, label="Force-Aware pi0.5 (14-D + 500Hz Adm)", color="#2f9e66")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Force-Safe Success Rate (%)")
    ax.set_title("Success Rate under Unseen Z-Shift (±2.8 mm)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    for i, (bv, fv) in enumerate(zip(b_sr, f_sr)):
        ax.text(i - w / 2, bv + 2, f"{bv:.0f}%", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, fv + 2, f"{fv:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel 2: Peak Contact Force Fz (N) per skill
    ax = axes[1]
    xt = np.arange(len(tasks))
    ax.bar(xt - w / 2, b_fz_max, w, label="Baseline pi0.5", color="#d95f5f")
    ax.bar(xt + w / 2, f_fz_max, w, label="Force-Aware pi0.5", color="#2f9e66")
    ax.axhline(1.25, color="#cc2222", linestyle="--", linewidth=1.2, label="Over-Press Limit (1.25 N)")
    ax.set_xticks(xt)
    ax.set_xticklabels(["A1 Bamboo", "A2 Sun", "B1 Align", "B2 Dip"], rotation=15)
    ax.set_ylabel("Peak Normal Force Fz (N)")
    ax.set_title("Peak Brush Contact Force (Crash Safety)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Fz(t) Time-Series Trace under dz_bm = +2.8 mm (A1 Bamboo)
    ax = axes[2]
    pos_key = [k for k in force_traces.keys() if "+2.8" in k]
    if pos_key:
        k = pos_key[0]
        bt = base_traces[k]["fz_meas"]
        ft = force_traces[k]["fz_meas"]
        ftgt = force_traces[k]["fz_target"]
        t_axis = np.arange(len(ft)) / 15.0
        ax.plot(t_axis[:len(bt)], bt, label="Baseline Fz (Pos-Only)", color="#d95f5f", linewidth=1.6, alpha=0.9)
        ax.plot(t_axis, ft, label="Force-Aware Fz (500Hz Adm)", color="#2f9e66", linewidth=1.8)
        ax.plot(t_axis, ftgt, label="VLA Predicted Fz_target", color="#2b6cb0", linestyle="--", linewidth=1.3)
        ax.axhline(1.25, color="#cc2222", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Normal Contact Force Fz (N)")
        ax.set_title("A1 Bamboo Fz(t) at Unseen dz_bm = +2.8 mm")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--baseline-ckpt",
        type=str,
        default=str(_paths.find_checkpoint("pi05_ab_v2_full")),
    )
    ap.add_argument(
        "--force-ckpt",
        type=str,
        default=str(_paths.find_checkpoint("pi05_force_v1")),
    )
    ap.add_argument("--episodes-per-task", type=int, default=5)
    ap.add_argument("--seed-base", type=int, default=95000)
    ap.add_argument("--n-action-steps", type=int, default=10)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task_seeds: dict[str, list[int]] = {}
    task_perturbs: dict[str, list[dict[str, float]]] = {}
    for t_idx, tk in enumerate(TASKS.keys()):
        seeds = [args.seed_base + t_idx * 100 + i for i in range(args.episodes_per_task)]
        task_seeds[tk] = seeds
        task_perturbs[tk] = _build_paired_perturbations(seeds)

    base_res, base_traces = _run_model_eval(
        args.baseline_ckpt, "baseline_7d", task_seeds, task_perturbs, args.n_action_steps, device
    )
    force_res, force_traces = _run_model_eval(
        args.force_ckpt, "force_14d", task_seeds, task_perturbs, args.n_action_steps, device
    )

    report: dict[str, Any] = {
        "baseline_checkpoint": args.baseline_ckpt,
        "force_checkpoint": args.force_ckpt,
        "episodes_per_task": args.episodes_per_task,
        "seed_base": args.seed_base,
        "dz_bm_mm_grid": [round(float(x), 2) for x in np.linspace(-2.8, 2.8, args.episodes_per_task)],
        "tasks": {},
    }

    b_all, f_all = [], []
    for tk in TASKS.keys():
        b_eps, f_eps = base_res[tk], force_res[tk]
        b_all.extend(b_eps)
        f_all.extend(f_eps)
        report["tasks"][tk] = {
            "prompt": TASKS[tk]["prompt"],
            "baseline": _summarize_task(b_eps, tk),
            "force_aware": _summarize_task(f_eps, tk),
            "baseline_episodes": b_eps,
            "force_aware_episodes": f_eps,
        }

    def _agg_overall(eps: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(eps))
        stroke_eps = [r for r in eps if r["task"] in ("skill_a1_bamboo", "skill_a2_sun")]
        return {
            "total_episodes": len(eps),
            "success_rate_pct": round(sum(1 for r in eps if r["success"]) / n * 100.0, 1),
            "geom_success_rate_pct": round(sum(1 for r in eps if r["geom_success"]) / n * 100.0, 1),
            "air_miss_rate_pct": round(sum(1 for r in eps if r.get("air_miss_episode", False)) / n * 100.0, 1),
            "over_press_rate_pct": round(sum(1 for r in eps if r.get("over_press_episode", False)) / n * 100.0, 1),
            "stroke_mean_err_mm": round(float(np.mean([r["mean_err_mm"] for r in stroke_eps])), 2) if stroke_eps else 0.0,
            "stroke_mean_coverage_pct": round(float(np.mean([r["coverage_pct"] for r in stroke_eps])), 1) if stroke_eps else 0.0,
            "stroke_mean_fz_N": round(float(np.mean([r["mean_fz_N"] for r in stroke_eps])), 3) if stroke_eps else 0.0,
            "stroke_max_fz_N": round(float(np.max([r["max_fz_N"] for r in stroke_eps])), 3) if stroke_eps else 0.0,
            "mean_step_ms": round(float(np.mean([r["mean_step_ms"] for r in eps])), 2),
        }

    report["overall"] = {
        "baseline": _agg_overall(b_all),
        "force_aware": _agg_overall(f_all),
    }

    rep_dir = FORCE_ROOT / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_json = rep_dir / "eval_force_vs_baseline.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    out_png = rep_dir / "force_vs_baseline_comparison.png"
    _make_comparison_plot(report, base_traces, force_traces, out_png)

    print("\n=== PAIRED EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2), flush=True)
    print(f"[eval] Saved report: {out_json}", flush=True)
    print(f"[eval] Saved plot:   {out_png}", flush=True)


if __name__ == "__main__":
    main()

