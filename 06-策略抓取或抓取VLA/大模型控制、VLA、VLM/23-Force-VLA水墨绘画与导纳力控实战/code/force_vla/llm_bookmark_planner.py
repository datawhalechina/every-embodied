"""Layer-1: LLM / Deterministic Offline Bookmark Painting Task Planner.

Takes a mood/theme string (e.g., "行路 · 映日墨竹") and produces a structured
JSON execution plan consisting of ordered language-conditioned subtasks for
the 3-Layer Force-VLA Bookmark Painting pipeline:

  1. z_calibrate      -> 3-point F/T touch-off Z-plane calibration
  2. skill_b1_align   -> Align brush to bookmark start position
  3. skill_b2_dip     -> Dip brush into scarlet (red) ink well
  4. skill_a2_sun     -> Paint red sun on the bookmark (force-regulated)
  5. wash_and_blot    -> Gentle swirl wash in silver basin + 3-spot sponge blot
  6. skill_b2_dip     -> Dip brush into sepia (black) ink well
  7. skill_a1_bamboo  -> Paint bamboo stalk on the bookmark (force-regulated)

Supports:
  - Deterministic offline planner (default, 100% reliable in headless Ubuntu runs).
  - Optional live OpenAI-compatible LLM API when `--use-llm` is passed and
    `OPENAI_API_KEY` is present in the environment (with schema validation and
    automatic fallback to deterministic plan on any error).
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


VALID_STAGES = {
    "z_calibrate",
    "skill_b1_align",
    "skill_b2_dip",
    "skill_a2_sun",
    "wash_and_blot",
    "skill_a1_bamboo",
}

DEFAULT_THEME = "行路 · 映日墨竹"


def build_offline_bookmark_plan(theme: str = DEFAULT_THEME) -> dict[str, Any]:
    """Deterministic Layer-1 bookmark task plan for the 3-layer Force-VLA pipeline."""
    theme_clean = str(theme).strip() or DEFAULT_THEME
    subtasks: list[dict[str, Any]] = [
        {
            "step_id": 1,
            "stage": "z_calibrate",
            "layer_executor": "layer3_ft_calibration",
            "prompt": "calibrate bookmark surface Z-plane via 3-point F/T touch-off",
            "ink_color": None,
            "nominal_fz_N": 0.08,
            "fz_profile": "touch_off_threshold_0.08N",
            "completion_criteria": {
                "all_probes_contacted": True,
                "residual_rms_mm_max": 0.30,
                "over_press_steps_max": 0,
            },
        },
        {
            "step_id": 2,
            "stage": "skill_b1_align",
            "layer_executor": "layer2_pi05_force_or_expert",
            "prompt": "align brush to bookmark start position",
            "ink_color": None,
            "nominal_fz_N": 0.0,
            "fz_profile": "free_space_hover_4mm",
            "completion_criteria": {
                "final_xy_err_mm_max": 5.5,
                "final_z_err_mm_max": 4.5,
                "vessel_collisions_max": 0,
                "over_press_steps_max": 0,
            },
        },
        {
            "step_id": 3,
            "stage": "skill_b2_dip",
            "layer_executor": "layer2_pi05_force_or_expert",
            "prompt": "dip brush into red ink well",
            "ink_color": "scarlet",
            "nominal_fz_N": 0.0,
            "fz_profile": "gentle_palette_dip_no_wall_hit",
            "completion_criteria": {
                "dip_reached": True,
                "end_lift_z_mm_min": 35.0,
                "vessel_collisions_max": 0,
                "over_press_steps_max": 0,
            },
        },
        {
            "step_id": 4,
            "stage": "skill_a2_sun",
            "layer_executor": "layer2_pi05_force_or_expert",
            "prompt": "paint red sun on the bookmark",
            "ink_color": "scarlet",
            "nominal_fz_N": 0.52,
            "fz_profile": "steady_sun_ring_0.45_0.60N",
            "completion_criteria": {
                "coverage_pct_min": 70.0,
                "mean_err_mm_max": 5.5,
                "vessel_collisions_max": 0,
                "over_press_steps_max": 0,
            },
        },
        {
            "step_id": 5,
            "stage": "wash_and_blot",
            "layer_executor": "layer3_motion_primitive",
            "prompt": "wash brush in water basin and blot on yellow sponge",
            "ink_color": None,
            "nominal_fz_N": 0.0,
            "fz_profile": "gentle_swirl_and_capillary_blot",
            "completion_criteria": {
                "wash_swirls_min": 7,
                "blot_spots_min": 3,
                "vessel_collisions_max": 0,
                "over_press_steps_max": 0,
            },
        },
        {
            "step_id": 6,
            "stage": "skill_b2_dip",
            "layer_executor": "layer2_pi05_force_or_expert",
            "prompt": "dip brush into black ink well",
            "ink_color": "sepia",
            "nominal_fz_N": 0.0,
            "fz_profile": "gentle_palette_dip_no_wall_hit",
            "completion_criteria": {
                "dip_reached": True,
                "end_lift_z_mm_min": 35.0,
                "vessel_collisions_max": 0,
                "over_press_steps_max": 0,
            },
        },
        {
            "step_id": 7,
            "stage": "skill_a1_bamboo",
            "layer_executor": "layer2_pi05_force_or_expert",
            "prompt": "paint bamboo stalk on the bookmark",
            "ink_color": "sepia",
            "nominal_fz_N": 0.48,
            "fz_profile": "modulated_calligraphy_0.22_0.72N",
            "completion_criteria": {
                "coverage_pct_min": 70.0,
                "mean_err_mm_max": 5.5,
                "vessel_collisions_max": 0,
                "over_press_steps_max": 0,
            },
        },
    ]

    return {
        "schema_version": "force_vla_plan_v1",
        "theme": theme_clean,
        "planner_backend": "offline_deterministic",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "design_rationale": (
            f"Theme '{theme_clean}': First calibrate bookmark Z-plane via 3-point F/T touch-off, "
            "align brush to bookmark reference, paint warm scarlet sun before dark sepia ink to "
            "prevent pigment cross-contamination, wash and blot via North Gate, then paint "
            "force-modulated sepia bamboo stalk with nodes."
        ),
        "subtasks": subtasks,
    }


def _validate_plan(plan: dict[str, Any]) -> bool:
    if not isinstance(plan, dict) or not isinstance(plan.get("subtasks"), list):
        return False
    if len(plan["subtasks"]) < 3:
        return False
    for st in plan["subtasks"]:
        if not isinstance(st, dict):
            return False
        if st.get("stage") not in VALID_STAGES:
            return False
        if not isinstance(st.get("prompt"), str) or not st["prompt"].strip():
            return False
    return True


def _call_openai_planner(theme: str, model: str = "gpt-4o-mini", timeout_s: float = 15.0) -> dict[str, Any] | None:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    url = f"{base_url}/chat/completions"

    system_msg = (
        "You are Layer-1 Task Planner for an AIRBOT P7 + G2P 6-axis F/T watercolor bookmark painting robot. "
        "Output ONLY valid JSON with keys: theme, design_rationale, subtasks (ordered list). "
        "Each subtask must have: step_id (int), stage (one of z_calibrate, skill_b1_align, skill_b2_dip, "
        "skill_a2_sun, wash_and_blot, skill_a1_bamboo), prompt (English VLA instruction), "
        "ink_color (null, 'scarlet', or 'sepia'), nominal_fz_N (float in [0.0, 0.8]), "
        "fz_profile (short string), completion_criteria (dict). "
        "Always start with z_calibrate, paint scarlet sun before washing and painting sepia bamboo."
    )
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": f"Create the full bookmark painting plan for theme: {theme}"},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        if _validate_plan(parsed):
            parsed["schema_version"] = "force_vla_plan_v1"
            parsed["planner_backend"] = f"openai_llm:{model}"
            parsed["created_at"] = datetime.now(timezone.utc).isoformat()
            return parsed
    except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError):
        return None
    return None


def generate_bookmark_plan(
    theme: str = DEFAULT_THEME,
    use_llm: bool = False,
    llm_model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Generate a structured Layer-1 bookmark painting plan (LLM if enabled & available, else offline)."""
    if use_llm:
        llm_plan = _call_openai_planner(theme, model=llm_model)
        if llm_plan is not None:
            return llm_plan
    return build_offline_bookmark_plan(theme)


def main() -> None:
    ap = argparse.ArgumentParser(description="Layer-1 LLM / Offline Bookmark Painting Planner")
    ap.add_argument("--theme", type=str, default=DEFAULT_THEME)
    ap.add_argument("--use-llm", action="store_true", help="Use OpenAI API if OPENAI_API_KEY is set")
    ap.add_argument("--llm-model", type=str, default="gpt-4o-mini")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    plan = generate_bookmark_plan(theme=args.theme, use_llm=args.use_llm, llm_model=args.llm_model)
    out_str = json.dumps(plan, ensure_ascii=False, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(out_str, encoding="utf-8")
        print(f"[planner] Saved plan ({plan['planner_backend']}, {len(plan['subtasks'])} subtasks) -> {out_p}")
    else:
        print(out_str)


if __name__ == "__main__":
    main()