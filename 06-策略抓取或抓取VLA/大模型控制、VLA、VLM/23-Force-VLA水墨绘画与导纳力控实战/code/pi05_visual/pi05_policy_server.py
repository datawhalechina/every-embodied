"""Lightweight HTTP+JSON pi0.5 Policy Server for RDK S600 openpi_runtime-style Client-Server deployment.

Serves our fine-tuned AIRBOT P7 A+B Painting pi0.5 checkpoint on port 18080:
  - GET  /health -> model metadata & status
  - POST /reset  -> reset action-chunk queue
  - POST /infer  -> accepts base64 JPEG top + wrist images, 7-DOF joint state, and language prompt;
                    returns 7-DOF action (or full 10-step action chunk) + server latency ms.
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


def _decode_b64_rgb(b64_str: str) -> torch.Tensor:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--n-action-steps", type=int, default=10)
    args = ap.parse_args()

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    ckpt = Path(args.checkpoint)
    print(f"[pi05-server] Loading {ckpt} ...", flush=True)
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
    print(f"[pi05-server] Ready on {args.host}:{args.port} (device={device}, n_action_steps={args.n_action_steps})", flush=True)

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
                t0 = time.perf_counter()
                frame_in = {
                    "observation.images.top": _decode_b64_rgb(data["top_b64"]),
                    "observation.images.wrist": _decode_b64_rgb(data["wrist_b64"]),
                    "observation.state": torch.tensor(data["state"], dtype=torch.float32),
                    "task": str(data["prompt"]),
                }
                batch = pre(frame_in)
                with torch.inference_mode():
                    act = policy.select_action(batch)
                act = post(act).squeeze(0).detach().cpu().numpy().tolist()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._send_json({
                    "ok": True,
                    "action": [round(float(x), 5) for x in act],
                    "server_ms": round(dt_ms, 2),
                })
                return
            self._send_json({"ok": False, "error": "not found"}, 404)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
