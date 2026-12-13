"""Force-Aware HTTP+JSON pi0.5 Policy Server for AIRBOT P7 + G2P 6-Axis F/T Sensor & RDK S600.

Serves the fine-tuned Force-Aware pi0.5 checkpoint (default port 18081):
  - GET  /health -> model metadata, 14-D state & 8-D action schema, device, status
  - POST /reset  -> reset action-chunk queue
  - POST /infer  -> accepts:
        * top_b64, wrist_b64: base64-encoded JPEG RGB frames
        * state (14-D): [j1..j7, fx, fy, fz, tx, ty, tz, contact_flag]
          OR joints (7-D) + wrench (6-D) [+ optional contact_flag]
        * prompt: language instruction string
      returns:
        * action (8-D): [q_target(7), fz_target(1)]
        * q_target (7-D rad), fz_target (N), server_ms
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

STATE_SCHEMA = [
    "j1", "j2", "j3", "j4", "j5", "j6", "j7",
    "fx", "fy", "fz", "tx", "ty", "tz", "contact_flag",
]
ACTION_SCHEMA = ["j1", "j2", "j3", "j4", "j5", "j6", "j7", "fz_target"]


def _decode_b64_rgb(b64_str: str) -> torch.Tensor:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _parse_state_14d(data: dict[str, Any]) -> torch.Tensor:
    if "state" in data and len(data["state"]) == 14:
        return torch.tensor(data["state"], dtype=torch.float32)
    if "joints" in data and "wrench" in data:
        joints = [float(x) for x in data["joints"]]
        wrench = [float(x) for x in data["wrench"]]
        if len(joints) != 7 or len(wrench) != 6:
            raise ValueError(f"Expected 7 joints and 6 wrench values, got {len(joints)} and {len(wrench)}")
        contact = float(data["contact_flag"]) if "contact_flag" in data else (1.0 if wrench[2] > 0.04 else 0.0)
        return torch.tensor(joints + wrench + [contact], dtype=torch.float32)
    raise ValueError("Provide either 14-D 'state' or 7-D 'joints' + 6-D 'wrench'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--n-action-steps", type=int, default=10)
    args = ap.parse_args()

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    ckpt = Path(args.checkpoint)
    print(f"[pi05-force-server] Loading {ckpt} ...", flush=True)
    policy = PI05Policy.from_pretrained(str(ckpt))
    policy.config.n_action_steps = int(args.n_action_steps)
    policy.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device)
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(ckpt),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    print(
        f"[pi05-force-server] Ready on {args.host}:{args.port} "
        f"(device={device}, n_action_steps={args.n_action_steps}, state=14D, action=8D)",
        flush=True,
    )

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            if self.path == "/health":
                self._send_json({
                    "ok": True,
                    "checkpoint": str(ckpt),
                    "device": str(device),
                    "n_action_steps": int(args.n_action_steps),
                    "state_dim": 14,
                    "state_schema": STATE_SCHEMA,
                    "action_dim": 8,
                    "action_schema": ACTION_SCHEMA,
                })
            else:
                self._send_json({"ok": False, "error": "not found"}, 404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if self.path == "/reset":
                policy.reset()
                self._send_json({"ok": True})
                return
            if self.path == "/infer":
                try:
                    t0 = time.perf_counter()
                    state_14 = _parse_state_14d(data)
                    frame_in = {
                        "observation.images.top": _decode_b64_rgb(data["top_b64"]),
                        "observation.images.wrist": _decode_b64_rgb(data["wrist_b64"]),
                        "observation.state": state_14,
                        "task": str(data["prompt"]),
                    }
                    batch = pre(frame_in)
                    with torch.inference_mode():
                        act = policy.select_action(batch)
                    act_list = post(act).squeeze(0).detach().cpu().numpy().tolist()
                    q_target = [round(float(x), 5) for x in act_list[:7]]
                    fz_target = round(float(np.clip(act_list[7], 0.0, 1.2)), 4)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self._send_json({
                        "ok": True,
                        "action": q_target + [fz_target],
                        "q_target": q_target,
                        "fz_target": fz_target,
                        "server_ms": round(dt_ms, 2),
                    })
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return
            self._send_json({"ok": False, "error": "not found"}, 404)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()

