"""Portable path & `sys.path` resolver for `23-Force-VLA水墨绘画与导纳力控实战/code/`.

Allows every script in `code/` to run out-of-the-box on any machine without editing
hardcoded paths. Large checkpoints (`pi05_ab_v2_full/`, `pi05_force_v1/`) and 3D CAD /
Isaac Sim study assets (`assets_3d/`) can be downloaded in one command from:
  https://huggingface.co/Datawhale/mindscape-bookmark-force-vla

Discovery order (override anytime with env vars):
  - `FORCE_VLA_HF_DIR`     : root directory created by `huggingface-cli download ... --local-dir ./hf_bundle`
  - `FORCE_VLA_CKPT_DIR`   : directory containing `pi05_ab_v2_full/` and/or `pi05_force_v1/`
  - `FORCE_VLA_ASSETS_DIR` : directory containing `AirBot_P7_URDF_V5/`, `meshes_g2/`, `artvip_dining_room/`, `realsense_d455/`, `textures/`, `cad_meshes_shared.usdc`
  - `FORCE_VLA_OUT_DIR`    : output root for reports, trajectories, and rendered videos (default: `<code_dir>/outputs`)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
CHAPTER_ROOT = CODE_ROOT.parent

SIM_VENUE_DIR = CODE_ROOT / "sim_venue"
BOOKMARK_V2_DIR = CODE_ROOT / "bookmark_v2"
P7_HF_DIR = CODE_ROOT / "p7_high_fidelity"
PI05_VISUAL_DIR = CODE_ROOT / "pi05_visual"
FORCE_VLA_DIR = CODE_ROOT / "force_vla"
ISAAC_FORCE_VLA_DIR = CODE_ROOT / "isaac_force_vla"
ROUTE_A_DIR = CODE_ROOT / "route_a_large_landscape"


def bootstrap_sys_path() -> None:
    """Ensure all sibling code modules are importable regardless of current working directory."""
    for p in (
        CODE_ROOT,
        SIM_VENUE_DIR,
        BOOKMARK_V2_DIR,
        P7_HF_DIR,
        PI05_VISUAL_DIR,
        FORCE_VLA_DIR,
        ISAAC_FORCE_VLA_DIR,
        ROUTE_A_DIR,
    ):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def out_root(subdir: str = "") -> Path:
    base = Path(os.environ.get("FORCE_VLA_OUT_DIR", str(CODE_ROOT / "outputs"))).expanduser().resolve()
    target = base / subdir if subdir else base
    target.mkdir(parents=True, exist_ok=True)
    return target


def _first_existing(candidates: list[Path], default: Path) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return default


def assets_3d_root() -> Path:
    env_assets = os.environ.get("FORCE_VLA_ASSETS_DIR", "").strip()
    env_hf = os.environ.get("FORCE_VLA_HF_DIR", "").strip()
    cands: list[Path] = []
    if env_assets:
        cands.append(Path(env_assets).expanduser())
    if env_hf:
        cands.append(Path(env_hf).expanduser() / "assets_3d")
    cands.extend([
        Path.cwd() / "hf_bundle" / "assets_3d",
        Path.cwd() / "assets_3d",
        CHAPTER_ROOT / "hf_bundle" / "assets_3d",
        CHAPTER_ROOT / "assets_3d",
        CODE_ROOT / "assets_3d",
    ])
    return _first_existing(cands, CHAPTER_ROOT / "hf_bundle" / "assets_3d")


def find_checkpoint(name: str) -> Path:
    """Resolve `pi05_ab_v2_full` or `pi05_force_v1` checkpoint directory."""
    env_ckpt = os.environ.get("FORCE_VLA_CKPT_DIR", "").strip()
    env_hf = os.environ.get("FORCE_VLA_HF_DIR", "").strip()
    cands: list[Path] = []
    if env_ckpt:
        cands.append(Path(env_ckpt).expanduser() / name)
    if env_hf:
        cands.append(Path(env_hf).expanduser() / name)
    cands.extend([
        Path.cwd() / "hf_bundle" / name,
        Path.cwd() / "checkpoints" / name,
        CHAPTER_ROOT / "hf_bundle" / name,
        CHAPTER_ROOT / "checkpoints" / name,
        CODE_ROOT / "checkpoints" / name,
    ])
    return _first_existing(cands, CHAPTER_ROOT / "hf_bundle" / name)


def p7_urdf_meshes_dir() -> Path:
    a = assets_3d_root()
    return _first_existing([
        a / "AirBot_P7_URDF_V5" / "meshes",
        P7_HF_DIR / "AirBot_P7_URDF_V5" / "meshes",
    ], a / "AirBot_P7_URDF_V5" / "meshes")


def g2_meshes_dir() -> Path:
    a = assets_3d_root()
    return _first_existing([
        a / "meshes_g2",
        P7_HF_DIR / "meshes_g2",
    ], a / "meshes_g2")


def shared_cad_usdc_path() -> Path:
    a = assets_3d_root()
    return _first_existing([
        a / "cad_meshes_shared.usdc",
        P7_HF_DIR / "isaac_usd_realcam" / "cad_meshes_shared.usdc",
    ], a / "cad_meshes_shared.usdc")


def hdri_path() -> Path:
    a = assets_3d_root()
    return _first_existing([
        a / "textures" / "qwantani_4k.hdr",
        a / "qwantani_4k.hdr",
    ], a / "textures" / "qwantani_4k.hdr")


def rsd455_usd_path() -> Path:
    a = assets_3d_root()
    return _first_existing([
        a / "realsense_d455" / "rsd455.usd",
        a / "RealSense" / "rsd455.usd",
    ], a / "realsense_d455" / "rsd455.usd")


def study_room_usd_path() -> Path:
    a = assets_3d_root()
    return _first_existing([
        a / "artvip_dining_room" / "diningroom.usd",
        a / "dining_room" / "diningroom.usd",
    ], a / "artvip_dining_room" / "diningroom.usd")


def teatable_usd_path() -> Path:
    a = assets_3d_root()
    return _first_existing([
        a / "artvip_dining_room" / "teatable" / "model_teatable.usd",
        a / "dining_room" / "teatable" / "model_teatable.usd",
    ], a / "artvip_dining_room" / "teatable" / "model_teatable.usd")


def assets_textures_dir() -> Path:
    a = assets_3d_root()
    return _first_existing([
        a / "textures",
        SIM_VENUE_DIR,
    ], a / "textures")


def mujoco_python_exe() -> Path:
    env_py = os.environ.get("FORCE_VLA_MUJOCO_PYTHON", "").strip()
    if env_py:
        return Path(env_py).expanduser()
    return Path(sys.executable)


bootstrap_sys_path()
