"""Light-to-Dark Conservative 5-Scale Chinese Ink & Mineral-Color Brushstroke Decomposition (v4)
for 《深山藏古寺》 (300 x 225 mm, 1600 x 1200 px, 5.333 px/mm).

Core Chinese Ink Painting Principles (`先淡后浓 · 计白当黑 · 墨分五色 · 斧劈皴擦`):
  - Layer 1 (Atmospheric Under-Wash, 淡墨/青绿/赭石打底):
      Full-canvas grid coverage using the *conservative upper-envelope tone* (72nd percentile)
      so EVERY mountain, slope, pine mass, and rock gets a seamless luminous wash while
      NEVER over-darkening mist, waterfall ribbons, temple roofs, or sunlit cliff facets.
  - Layer 2 (Mid-Scale Mountain & Foliage Modeling, 中墨塑形与青绿赭石设色):
      Full-canvas bilateral-guided flowing strokes (`softness=0.95px`) building cohesive
      mountain volumes, celadon slopes, warm ochre rock planes, and pine canopies.
  - Layer 3 (Fine Cunfa Rock Striations & Water Ripples, 小笔细皴):
      Crisp directional `斧劈皴/披麻皴` strokes following the bilateral structure tensor,
      modeling rock facets, stream boulders, temple masonry, and foliage texture.
  - Layer 4 (Focal Deep-Ink Detail, Gain-Verified Structural Contours, Landmarks & Calligraphy):
      Fine `狼毫` brush (`0.35–1.15 mm`) tracing dark pine trunk/branches/needles, ancient
      temple eaves & pagoda spire, waterfall cliff rims, distant crest trees, and crisp
      Zhang-Suen top-left calligraphy (`深山藏古寺 / 雲深不知處 / 流水入幽林`).
  - Layer 5 (Authentic Dual Cinnabar Seals, 双朱砂印章):
      Upper solid `阴文` seal (filled via parallel fine strokes preserving inner white glyph)
      + lower delicate `阳文` seal (Zhang-Suen thinned seal script).

Honesty guarantee:
  Preview rendering starts from a blank procedural Xuan-paper texture and deposits ONLY the
  extracted strokes. Zero pixels are ever copied or blended from `ref_shenshan.jpg`.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import sys
_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
WORK_DIR = _paths.out_root("route_a_large_landscape")
REF_PATH = Path(__file__).resolve().parent / "ref_shenshan.jpg"
STROKES_JSON = WORK_DIR / "shenshan_strokes.json"
PREVIEW_PNG = WORK_DIR / "strokes_preview_check.png"

# Verified 4:3 maximum comfortable AIRBOT P7 canvas (fits inside 320 x 240 mm felt pad)
CANVAS_W_MM = 300.0
CANVAS_H_MM = 225.0
W_PX = 1600
H_PX = 1200
PX_PER_MM = W_PX / CANVAS_W_MM  # 5.333333... px/mm

# Authentic warm antique Xuan paper base RGB (100% synthetic procedural base)
PAPER_WHITE_RGB = np.array([224.0, 210.0, 195.0], dtype=np.float32)

PALETTE_MAP = {
    "pale_mist_ink": "indigo_cyan",
    "mineral_green": "emerald_bamboo",
    "burnt_ochre": "burnt_ochre",
    "mid_sumi_ink": "sumi_ink",
    "deep_sumi_ink": "sumi_ink",
    "cinnabar_seal": "vermilion",
}


def make_blank_xuan_paper(w: int = W_PX, h: int = H_PX, seed: int = 2026) -> np.ndarray:
    """Create blank warm antique Xuan paper (RGB uint8) with multi-scale paper fibers. Zero reference pixels."""
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), PAPER_WHITE_RGB, dtype=np.float32)
    for scale, amp in ((96, 3.0), (28, 1.8), (8, 1.1), (3, 0.7)):
        n = rng.normal(0.0, amp, (max(2, h // scale), max(2, w // scale), 1)).astype(np.float32)
        n_up = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
        base += n_up
    h_grain = rng.normal(0.0, 0.75, (h, max(4, w // 32), 1)).astype(np.float32)
    base += cv2.resize(h_grain, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    vignette = ((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 8.0
    base[..., 0] -= vignette * 0.36
    base[..., 1] -= vignette * 0.48
    base[..., 2] -= vignette * 0.65
    return np.clip(base, 0, 255).astype(np.uint8)


def make_paper_fiber_grain(w: int = W_PX, h: int = H_PX, seed: int = 202607) -> np.ndarray:
    """Deterministic Xuan-paper surface tooth map in [0.76, 1.06] for organic bristle/dry-brush texture."""
    rng = np.random.default_rng(seed)
    fine = rng.normal(0.0, 0.11, (max(4, h // 2), max(4, w // 2))).astype(np.float32)
    fine = cv2.resize(fine, (w, h), interpolation=cv2.INTER_LINEAR)
    med = rng.normal(0.0, 0.06, (max(4, h // 7), max(4, w // 7))).astype(np.float32)
    med = cv2.resize(med, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(0.95 + fine + med, 0.76, 1.06).astype(np.float32)


def composite_ink_roi(
    roi: np.ndarray,
    mask: np.ndarray,
    rgb: tuple[float, float, float] | np.ndarray,
    alpha: float,
    batch: str,
    fiber_roi: np.ndarray | None = None,
    dryness: float = 0.0,
) -> np.ndarray:
    """Physically grounded translucent sumi-ink & semi-opaque mineral pigment absorption blending."""
    m = mask
    if fiber_roi is not None and dryness > 0.01:
        m = np.clip(m * ((1.0 - dryness) + dryness * fiber_roi), 0.0, 1.0)
    a = np.clip(m * float(alpha), 0.0, 0.96)[..., None]
    col = np.asarray(rgb, dtype=np.float32)[None, None, :]
    col_norm = np.clip(col / PAPER_WHITE_RGB[None, None, :], 0.04, 1.08)
    if batch in ("mineral_green", "burnt_ochre", "cinnabar_seal"):
        # Mineral pigments (`石青/石绿/赭石/朱砂`) carry semi-opaque body over paper & washes
        ink_mix = roi * col_norm * 0.36 + col * 0.64
    else:
        # Sumi ink (`墨分五色`): translucent subtractive absorption; lighter wash never washes dark ink milky
        ink_mix = np.minimum(roi, roi * col_norm * 0.58 + col * 0.42)
    return roi * (1.0 - a) + ink_mix * a


def render_stroke_mask_roi(
    pts_px: np.ndarray,
    rs_px: np.ndarray,
    softness_px: float,
    h: int,
    w: int,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Render a smooth anti-aliased variable-width brushstroke mask inside a tight ROI.
    Uses 2x supersampling for fine strokes (max_r < 3.6 px) so 0.35 mm nib lines are razor-sharp.
    """
    max_r = float(np.max(rs_px))
    pad = int(math.ceil(max_r + softness_px * 3.0 + 3.0))
    x0 = max(0, int(math.floor(float(np.min(pts_px[:, 0])))) - pad)
    y0 = max(0, int(math.floor(float(np.min(pts_px[:, 1])))) - pad)
    x1 = min(w, int(math.ceil(float(np.max(pts_px[:, 0])))) + pad + 1)
    y1 = min(h, int(math.ceil(float(np.max(pts_px[:, 1])))) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0, 0), np.empty((0, 0), dtype=np.float32)

    rw = x1 - x0
    rh = y1 - y0
    ss = 2 if max_r < 3.6 else 1
    mask_ss = np.zeros((rh * ss, rw * ss), dtype=np.float32)

    if len(pts_px) == 1:
        cx = int(round((pts_px[0, 0] - x0) * ss))
        cy = int(round((pts_px[0, 1] - y0) * ss))
        cr = max(1, int(round(rs_px[0] * ss)))
        cv2.circle(mask_ss, (cx, cy), cr, 1.0, -1, cv2.LINE_AA)
    else:
        seg_lens = np.linalg.norm(np.diff(pts_px, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        tot = float(cum[-1])
        if tot < 1e-4:
            cx = int(round((pts_px[0, 0] - x0) * ss))
            cy = int(round((pts_px[0, 1] - y0) * ss))
            cr = max(1, int(round(rs_px[0] * ss)))
            cv2.circle(mask_ss, (cx, cy), cr, 1.0, -1, cv2.LINE_AA)
        else:
            step_px = max(0.55, min(2.2, float(np.min(rs_px)) * 0.45))
            n_samples = max(2, int(math.ceil(tot / step_px)) + 1)
            u = np.linspace(0.0, tot, n_samples)
            xs = (np.interp(u, cum, pts_px[:, 0]) - x0) * ss
            ys = (np.interp(u, cum, pts_px[:, 1]) - y0) * ss
            rs = rs_px[0] if len(rs_px) == 1 else np.interp(u, cum, rs_px)
            if np.ndim(rs) == 0:
                rs = np.full(n_samples, float(rs))
            rs_s = np.maximum(1, np.rint(rs * ss).astype(np.int32))
            xs_i = np.rint(xs).astype(np.int32)
            ys_i = np.rint(ys).astype(np.int32)
            for xi, yi, ri in zip(xs_i.tolist(), ys_i.tolist(), rs_s.tolist()):
                cv2.circle(mask_ss, (xi, yi), ri, 1.0, -1, cv2.LINE_AA)

    mask = cv2.resize(mask_ss, (rw, rh), interpolation=cv2.INTER_AREA) if ss > 1 else mask_ss
    if softness_px > 0.20:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=softness_px, sigmaY=softness_px)
    return (x0, y0, x1, y1), mask


def stamp_stroke_on_canvas(
    canvas_f32: np.ndarray,
    pts_mm: list[list[float]],
    widths_mm: list[float],
    rgb: tuple[float, float, float] | list[float],
    alpha: float,
    softness_px: float = 1.0,
    batch: str = "mid_sumi_ink",
    fiber_map: np.ndarray | None = None,
    dryness: float = 0.0,
) -> None:
    """Deposit a single brushstroke onto canvas_f32 (RGB float32, 0..255)."""
    h, w = canvas_f32.shape[:2]
    pts = np.asarray(pts_mm, dtype=np.float64) * PX_PER_MM
    ws = np.asarray(widths_mm, dtype=np.float64)
    if len(pts) == 0:
        return
    rs_px = np.maximum(0.42, ws * PX_PER_MM * 0.5)
    bbox, mask = render_stroke_mask_roi(pts, rs_px, softness_px, h, w)
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return
    fiber_roi = fiber_map[y0:y1, x0:x1] if fiber_map is not None else None
    canvas_f32[y0:y1, x0:x1] = composite_ink_roi(
        canvas_f32[y0:y1, x0:x1], mask, rgb, alpha, batch, fiber_roi=fiber_roi, dryness=dryness
    )


def eval_stroke_gain(
    canvas_f32: np.ndarray,
    target_f32: np.ndarray,
    weight_map: np.ndarray,
    bright_mask: np.ndarray,
    fiber_map: np.ndarray,
    pts_mm: list[list[float]],
    widths_mm: list[float],
    rgb: tuple[float, float, float],
    alpha: float,
    softness_px: float,
    batch: str,
    dryness: float,
    over_dark_penalty: float = 1.0,
) -> tuple[float, tuple[int, int, int, int], np.ndarray]:
    """Evaluate weighted L2 error reduction with conservative light-to-dark over-darkening guard."""
    h, w = canvas_f32.shape[:2]
    pts = np.asarray(pts_mm, dtype=np.float64) * PX_PER_MM
    ws = np.asarray(widths_mm, dtype=np.float64)
    rs_px = np.maximum(0.42, ws * PX_PER_MM * 0.5)
    bbox, mask = render_stroke_mask_roi(pts, rs_px, softness_px, h, w)
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return -1e9, (0, 0, 0, 0), np.empty((0, 0, 3), dtype=np.float32)

    roi_before = canvas_f32[y0:y1, x0:x1]
    roi_after = composite_ink_roi(
        roi_before, mask, rgb, alpha, batch, fiber_roi=fiber_map[y0:y1, x0:x1], dryness=dryness
    )

    tgt = target_f32[y0:y1, x0:x1]
    wm = weight_map[y0:y1, x0:x1]
    bmask = bright_mask[y0:y1, x0:x1]

    d_before = roi_before - tgt
    d_after = roi_after - tgt
    sq_before = np.sum(d_before * d_before, axis=2)
    sq_after = np.sum(d_after * d_after, axis=2)

    # Strong conservative over-darkening guard in early layers so light highlights/mist/waterfall stay pure!
    over_dark = np.maximum(0.0, tgt - roi_after - 2.0)
    od_sq = np.sum(over_dark * over_dark, axis=2)
    od_mult = over_dark_penalty * (0.65 + 2.5 * bmask)

    err_before = float(np.sum(sq_before * wm))
    err_after = float(np.sum((sq_after + od_sq * od_mult) * wm))
    return (err_before - err_after), bbox, roi_after


def compute_tangent_field(gray_f32: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Structure-tensor tangent direction (tx, ty)."""
    blurred = cv2.GaussianBlur(gray_f32, (0, 0), sigmaX=sigma, sigmaY=sigma) if sigma > 0.3 else gray_f32
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    j_sig = max(0.9, sigma * 1.5)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=j_sig, sigmaY=j_sig)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=j_sig, sigmaY=j_sig)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=j_sig, sigmaY=j_sig)
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + math.pi * 0.5
    return np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)


def build_importance_maps(target_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Spatial attention weight map + bright/local-highlight protection mask + edge map + dist-to-bright."""
    h, w = target_f32.shape[:2]
    lum = (0.299 * target_f32[..., 0] + 0.587 * target_f32[..., 1] + 0.114 * target_f32[..., 2]).astype(np.float32)
    bright_global = np.clip((lum - 194.0) / 20.0, 0.0, 1.0).astype(np.float32)
    # Local bright highlights (sunlit temple roof, arched gate, stone steps, waterfall foam, rock ridges)
    lum_local = cv2.GaussianBlur(lum, (0, 0), sigmaX=15.0, sigmaY=15.0)
    bright_local = np.clip((lum - lum_local - 10.0) / 22.0, 0.0, 1.0).astype(np.float32)
    bright_mask = np.clip(np.maximum(bright_global, bright_local * 0.85), 0.0, 1.0).astype(np.float32)

    # Distance (in px) to nearest bright mist/sky/waterfall pixel -> clamps broad brush radius to prevent halos!
    non_bright = (lum < 194.0).astype(np.uint8)
    dist_bright = cv2.distanceTransform(non_bright, cv2.DIST_L2, 5).astype(np.float32)

    wm = np.ones((h, w), dtype=np.float32)
    # Distant misty mountain ridges
    wm[0 : int(h * 0.42), int(w * 0.12) : w] = np.maximum(wm[0 : int(h * 0.42), int(w * 0.12) : w], 1.35)
    # Foreground gnarled pine tree
    wm[int(h * 0.36) : int(h * 0.80), 0 : int(w * 0.54)] = np.maximum(
        wm[int(h * 0.36) : int(h * 0.80), 0 : int(w * 0.54)], 1.75
    )
    # Waterfall & stream rocks
    wm[int(h * 0.40) : int(h * 0.98), int(w * 0.45) : int(w * 0.97)] = np.maximum(
        wm[int(h * 0.40) : int(h * 0.98), int(w * 0.45) : int(w * 0.97)], 1.60
    )
    # Ancient Temple & Pagoda (highest architectural priority!)
    wm[int(h * 0.22) : int(h * 0.56), int(w * 0.58) : int(w * 0.82)] = 2.8

    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)
    edge_norm = edge_mag / (float(np.percentile(edge_mag, 96)) + 1e-6)
    return wm, bright_mask, np.clip(edge_norm, 0.0, 2.5).astype(np.float32), dist_bright


def trace_flowing_stroke(
    sx: float,
    sy: float,
    tx: np.ndarray,
    ty: np.ndarray,
    guide_f32: np.ndarray,
    target_full: np.ndarray,
    canvas_f32: np.ndarray,
    step_px: float,
    max_steps: int,
    color_tol: float,
    lum_ceil: float,
    exclude_mask: np.ndarray,
    roi_bounds: tuple[int, int, int, int],
    tone_percentile: float,
) -> tuple[list[tuple[float, float]], np.ndarray, np.ndarray]:
    """Trace a long flowing edge-preserving brushstroke guided by bilateral-smoothed guide_f32.
    Uses `tone_percentile` (e.g. 72 in Layer 1, 52 in Layer 2, 38 in Layer 3, 28 in Layer 4)
    so washes strictly progress Light-to-Dark (`先淡后浓`).
    """
    h, w = guide_f32.shape[:2]
    bx0, by0, bx1, by1 = roi_bounds
    ix0 = int(np.clip(round(sx), 0, w - 1))
    iy0 = int(np.clip(round(sy), 0, h - 1))
    seed_col = guide_f32[iy0, ix0].copy()

    def _walk(sign: float) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        x, y = float(sx), float(sy)
        prev_dx, prev_dy = 0.0, 0.0
        for _ in range(max_steps):
            ix = int(np.clip(round(x), 0, w - 1))
            iy = int(np.clip(round(y), 0, h - 1))
            dx = float(tx[iy, ix]) * sign
            dy = float(ty[iy, ix]) * sign
            if prev_dx != 0.0 or prev_dy != 0.0:
                if dx * prev_dx + dy * prev_dy < 0.0:
                    dx, dy = -dx, -dy
                dx = 0.65 * dx + 0.35 * prev_dx
                dy = 0.65 * dy + 0.35 * prev_dy
                nrm = math.hypot(dx, dy)
                if nrm > 1e-6:
                    dx /= nrm
                    dy /= nrm
            nx = x + dx * step_px
            ny = y + dy * step_px
            if nx < bx0 or nx >= bx1 or ny < by0 or ny >= by1:
                break
            inx, iny = int(round(nx)), int(round(ny))
            if exclude_mask[iny, inx]:
                break
            gp = guide_f32[iny, inx]
            tp = target_full[iny, inx]
            g_lum = 0.299 * float(gp[0]) + 0.587 * float(gp[1]) + 0.114 * float(gp[2])
            t_lum = 0.299 * float(tp[0]) + 0.587 * float(tp[1]) + 0.114 * float(tp[2])
            if g_lum > lum_ceil or t_lum > lum_ceil + 6.0:
                break
            if float(np.linalg.norm(gp - seed_col)) > color_tol:
                break
            # Stop if canvas is already darker than target along the path
            can_p = canvas_f32[iny, inx]
            if float(np.mean(can_p - tp)) < -12.0:
                break
            pts.append((nx, ny))
            x, y = nx, ny
            prev_dx, prev_dy = dx, dy
        return pts

    half_steps = max(2, max_steps // 2)
    fwd = _walk(+1.0)[:half_steps]
    bwd = _walk(-1.0)[:half_steps]
    pts = list(reversed(bwd)) + [(float(sx), float(sy))] + fwd

    # Sample target & canvas along path (using local percentile for light-to-dark discipline!)
    tgt_cols = np.array(
        [target_full[int(np.clip(round(y), 0, h - 1)), int(np.clip(round(x), 0, w - 1))] for x, y in pts],
        dtype=np.float32,
    )
    can_cols = np.array(
        [canvas_f32[int(np.clip(round(y), 0, h - 1)), int(np.clip(round(x), 0, w - 1))] for x, y in pts],
        dtype=np.float32,
    )
    chosen_tgt = np.percentile(tgt_cols, tone_percentile, axis=0).astype(np.float32)
    return pts, chosen_tgt, np.mean(can_cols, axis=0)


def classify_color_batch(rgb: np.ndarray, layer: int) -> str:
    """Classify pigment relative to authentic antique Xuan paper white (224, 210, 195)."""
    rn = float(rgb[0]) / float(PAPER_WHITE_RGB[0])
    gn = float(rgb[1]) / float(PAPER_WHITE_RGB[1])
    bn = float(rgb[2]) / float(PAPER_WHITE_RGB[2])
    warmth = rn - bn
    greenness = gn - 0.5 * (rn + bn)
    coolness = bn - rn
    lum = 0.299 * float(rgb[0]) + 0.587 * float(rgb[1]) + 0.114 * float(rgb[2])

    if layer == 1:
        if warmth > 0.026:
            return "burnt_ochre"
        if (greenness > 0.0068 or (coolness > 0.015 and gn >= rn - 0.003)) and lum < 176.0:
            return "mineral_green"
        return "pale_mist_ink"
    elif layer in (2, 3):
        if warmth > 0.028 and lum > 56.0:
            return "burnt_ochre"
        if (greenness > 0.0068 or (coolness > 0.015 and gn >= rn - 0.003)) and 66.0 < lum < 178.0:
            return "mineral_green"
        return "mid_sumi_ink"
    else:
        if warmth > 0.036 and lum > 74.0:
            return "burnt_ochre"
        if greenness > 0.0085 and 80.0 < lum < 176.0:
            return "mineral_green"
        return "deep_sumi_ink"


def refine_pigment_rgb(tgt_col: np.ndarray, can_col: np.ndarray, alpha: float, batch: str, layer: int) -> tuple[float, float, float]:
    """Compute target pigment RGB; conservative in Layer 1, rich & responsive in Layers 2-4."""
    if layer == 1:
        # Strict light-to-dark base wash: never overshoot darker than chosen upper-envelope tone!
        comp = np.clip(tgt_col, 72.0, 214.0)
    else:
        deficit = np.maximum(0.0, can_col - tgt_col)
        comp = np.clip(tgt_col - deficit * (0.16 * (1.0 - alpha)), 14.0, 214.0)
    r, g, b = float(comp[0]), float(comp[1]), float(comp[2])
    if batch == "pale_mist_ink":
        return (float(np.clip(r, 88.0, 212.0)), float(np.clip(g, 84.0, 206.0)), float(np.clip(b, 80.0, 198.0)))
    if batch == "mineral_green":
        return (
            float(np.clip(r * 0.96, 56.0, 198.0)),
            float(np.clip(g * 1.01 + 1.5, 62.0, 204.0)),
            float(np.clip(b * 0.99 + 1.0, 58.0, 196.0)),
        )
    if batch == "burnt_ochre":
        return (
            float(np.clip(r * 1.02 + 1.5, 68.0, 212.0)),
            float(np.clip(g * 0.97, 52.0, 190.0)),
            float(np.clip(b * 0.92, 42.0, 168.0)),
        )
    if batch == "mid_sumi_ink":
        return (float(np.clip(r, 32.0, 194.0)), float(np.clip(g, 30.0, 188.0)), float(np.clip(b, 28.0, 178.0)))
    if batch == "deep_sumi_ink":
        return (float(np.clip(r, 14.0, 152.0)), float(np.clip(g, 13.0, 146.0)), float(np.clip(b, 12.0, 138.0)))
    return (174.0, 48.0, 40.0)


def generate_full_coverage_layer(
    canvas_f32: np.ndarray,
    guide_f32: np.ndarray,
    target_full: np.ndarray,
    weight_map: np.ndarray,
    bright_mask: np.ndarray,
    edge_norm: np.ndarray,
    dist_bright: np.ndarray,
    fiber_map: np.ndarray,
    layer: int,
    grid_step: int,
    tangent_sigma: float,
    width_mm_range: tuple[float, float],
    alpha_val: float,
    softness_px: float,
    dryness: float,
    step_px: float,
    max_steps: int,
    color_tol: float,
    lum_ceil: float,
    tone_percentile: float,
    over_dark_penalty: float,
    max_strokes: int,
    cell_err_thresh: float,
    min_gain: float,
    exclude_mask: np.ndarray,
    rng: np.random.Generator,
    roi_bounds: tuple[int, int, int, int] | None = None,
    press_val: float = 0.50,
    shuffle_cells: bool = False,
    precision_flag: bool = False,
) -> list[dict[str, Any]]:
    """Full-canvas grid-covered painterly layer.
    When `shuffle_cells=True` (Layers 1–2), visits EVERY qualifying cell across the whole image
    (distant peaks, mid cliffs, foreground rocks, pine, temple) so no region is ever starved!
    """
    h, w = canvas_f32.shape[:2]
    bx0, by0, bx1, by1 = roi_bounds if roi_bounds is not None else (5, 5, w - 5, h - 5)

    gray = cv2.cvtColor(np.clip(guide_f32, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    tx, ty = compute_tangent_field(gray, sigma=tangent_sigma)

    diff_dark = np.maximum(0.0, canvas_f32 - target_full)
    err_dark = np.sqrt(np.sum(diff_dark * diff_dark, axis=2))
    diff_rgb = canvas_f32 - target_full
    err_rgb = np.sqrt(np.sum(diff_rgb * diff_rgb, axis=2))
    err_map = (0.82 * err_dark + 0.22 * err_rgb) * np.sqrt(weight_map)
    err_map[exclude_mask] = 0.0

    cells: list[tuple[float, float, float]] = []
    oy = int(rng.integers(0, max(1, grid_step // 2)))
    ox = int(rng.integers(0, max(1, grid_step // 2)))
    for cy0 in range(by0 + oy, by1, grid_step):
        cy1 = min(by1, cy0 + grid_step)
        for cx0 in range(bx0 + ox, bx1, grid_step):
            cx1 = min(bx1, cx0 + grid_step)
            patch = err_map[cy0:cy1, cx0:cx1]
            if patch.size == 0:
                continue
            flat_idx = int(np.argmax(patch))
            max_e = float(patch.ravel()[flat_idx])
            if max_e < cell_err_thresh:
                continue
            ly, lx = divmod(flat_idx, cx1 - cx0)
            sy = float(cy0 + ly)
            sx = float(cx0 + lx)
            tp = target_full[int(sy), int(sx)]
            if 0.299 * tp[0] + 0.587 * tp[1] + 0.114 * tp[2] > lum_ceil:
                continue
            cells.append((max_e, sx, sy))

    if shuffle_cells:
        rng.shuffle(cells)  # type: ignore[arg-type]
    else:
        cells.sort(key=lambda t: -t[0])

    w_min, w_max = width_mm_range
    strokes: list[dict[str, Any]] = []

    for _, sx, sy in cells:
        if len(strokes) >= max_strokes:
            break
        ix, iy = int(sx), int(sy)
        cur_d = np.maximum(0.0, canvas_f32[iy, ix] - target_full[iy, ix])
        cur_rgb = canvas_f32[iy, ix] - target_full[iy, ix]
        cur_e = (0.82 * float(np.linalg.norm(cur_d)) + 0.22 * float(np.linalg.norm(cur_rgb))) * math.sqrt(float(weight_map[iy, ix]))
        if cur_e < cell_err_thresh * 0.72:
            continue

        pts_px, tgt_col, can_col = trace_flowing_stroke(
            sx, sy, tx, ty, guide_f32, target_full, canvas_f32,
            step_px=step_px, max_steps=max_steps, color_tol=color_tol,
            lum_ceil=lum_ceil, exclude_mask=exclude_mask, roi_bounds=(bx0, by0, bx1, by1),
            tone_percentile=tone_percentile,
        )
        if len(pts_px) < 2:
            if layer >= 3:
                dtx, dty = float(tx[iy, ix]), float(ty[iy, ix])
                half_l = max(1.6, step_px * 0.65)
                pts_px = [
                    (float(np.clip(sx - dtx * half_l, bx0, bx1 - 1)), float(np.clip(sy - dty * half_l, by0, by1 - 1))),
                    (float(np.clip(sx + dtx * half_l, bx0, bx1 - 1)), float(np.clip(sy + dty * half_l, by0, by1 - 1))),
                ]
                tgt_col = target_full[iy, ix].copy()
                can_col = canvas_f32[iy, ix].copy()
            else:
                continue

        pts_arr = np.asarray(pts_px, dtype=np.float32).reshape(-1, 1, 2)
        eps = 1.5 if layer == 1 else (1.0 if layer == 2 else (0.80 if layer == 3 else 0.60))
        approx = cv2.approxPolyDP(pts_arr, eps, False).reshape(-1, 2)
        if len(approx) < 2:
            approx = np.asarray([pts_px[0], pts_px[-1]], dtype=np.float32)

        pts_mm = [[round(float(p[0] / PX_PER_MM), 2), round(float(p[1] / PX_PER_MM), 2)] for p in approx]

        local_edge = float(
            np.mean([edge_norm[int(np.clip(round(p[1]), 0, h - 1)), int(np.clip(round(p[0]), 0, w - 1))] for p in approx])
        )
        # Clamp per-point brush width to distance-to-bright-mist so washes NEVER spill halos into sky/waterfall/temple roof!
        edge_shrink = float(np.clip(1.0 - 0.48 * local_edge, 0.32, 1.0))
        base_w = float(np.clip(w_min + (w_max - w_min) * edge_shrink * float(rng.uniform(0.78, 1.05)), w_min, w_max))

        batch = classify_color_batch(tgt_col, layer)
        rgb = refine_pigment_rgb(tgt_col, can_col, alpha_val, batch, layer)

        n_p = len(pts_mm)
        pt_max_w = [
            max(w_min * 0.55, (float(dist_bright[int(np.clip(round(p[1]), 0, h - 1)), int(np.clip(round(p[0]), 0, w - 1))]) * 1.75 + 2.2) / PX_PER_MM)
            for p in approx
        ]

        def _make_widths(bw: float) -> list[float]:
            ws = []
            for i in range(n_p):
                t = i / max(1, n_p - 1)
                taper = (0.58 + 0.42 * (math.sin(math.pi * t) ** 0.7)) if n_p >= 3 else 0.90
                wi = min(bw * taper, pt_max_w[i])
                ws.append(round(max(0.30, wi), 2))
            return ws

        widths_mm = _make_widths(base_w)
        gain, bbox, roi_after = eval_stroke_gain(
            canvas_f32, target_full, weight_map, bright_mask, fiber_map,
            pts_mm, widths_mm, rgb, alpha_val, softness_px, batch, dryness,
            over_dark_penalty=over_dark_penalty,
        )

        # Retry with narrower nib if wide nib spilled across an edge
        if gain <= min_gain and base_w > w_min * 1.12:
            slim_w = max(w_min, base_w * 0.56)
            w_alt = _make_widths(slim_w)
            g_alt, b_alt, r_alt = eval_stroke_gain(
                canvas_f32, target_full, weight_map, bright_mask, fiber_map,
                pts_mm, w_alt, rgb, alpha_val, softness_px * 0.72, batch, dryness,
                over_dark_penalty=over_dark_penalty,
            )
            if g_alt > gain:
                gain, bbox, roi_after, widths_mm = g_alt, b_alt, r_alt, w_alt

        if gain > min_gain:
            x0, y0, x1, y1 = bbox
            canvas_f32[y0:y1, x0:x1] = roi_after
            st: dict[str, Any] = {
                "layer": layer,
                "batch": batch,
                "palette_well": PALETTE_MAP[batch],
                "pts_mm": pts_mm,
                "widths_mm": widths_mm,
                "rgb": [round(rgb[0], 1), round(rgb[1], 1), round(rgb[2], 1)],
                "alpha": round(alpha_val, 3),
                "softness_px": round(softness_px, 2),
                "dryness": round(dryness, 2),
                "press": round(press_val, 2),
            }
            if precision_flag:
                st["precision"] = True
            strokes.append(st)

    return strokes


def extract_gain_verified_ink_contours(
    canvas_f32: np.ndarray,
    target_u8: np.ndarray,
    weight_map: np.ndarray,
    bright_mask: np.ndarray,
    fiber_map: np.ndarray,
    exclude_mask: np.ndarray,
    max_strokes: int = 420,
) -> list[dict[str, Any]]:
    """Extract crisp Chinese brush structural linework (`勾勒`: temple eaves, pagoda spire,
    pine trunk/branches, waterfall cliff edges, distant peak ridges) and ONLY commit curves
    that strictly reduce weighted L2 error against `target_full` (zero random Canny worms!).
    """
    target_f32 = target_u8.astype(np.float32)
    gray_u8 = cv2.cvtColor(target_u8, cv2.COLOR_RGB2GRAY)
    h, w = gray_u8.shape

    # Extract dark ridge/valley medial lines using morphological black-hat + local darkness mask
    # Traces ACTUAL dark ink line centers (temple roofs, pagoda tiers, pine branches, cliff cracks)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    blackhat = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, k5)
    dark_lines = ((blackhat > 16) & (gray_u8 < 148)).astype(np.uint8) * 255
    # High-sensitivity architectural contour pass for Ancient Temple & Pagoda (`古寺飞檐、宝塔、石阶拱门`)
    tx0, tx1 = int(w * 0.58), int(w * 0.81)
    ty0, ty1 = int(h * 0.22), int(h * 0.55)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bh_t = cv2.morphologyEx(gray_u8[ty0:ty1, tx0:tx1], cv2.MORPH_BLACKHAT, k3)
    temple_bh = ((bh_t > 8) & (gray_u8[ty0:ty1, tx0:tx1] < 176)).astype(np.uint8) * 255
    temple_canny = cv2.Canny(cv2.bilateralFilter(gray_u8[ty0:ty1, tx0:tx1], 5, 25, 25), 24, 72)
    temple_canny[gray_u8[ty0:ty1, tx0:tx1] > 180] = 0
    dark_lines[ty0:ty1, tx0:tx1] = cv2.bitwise_or(
        dark_lines[ty0:ty1, tx0:tx1], cv2.bitwise_or(temple_bh, temple_canny)
    )
    # High-sensitivity crisp pine-branch & needle pass (`前景劲松枝干松针`)
    px0, px1 = 6, int(w * 0.53)
    py0, py1 = int(h * 0.37), int(h * 0.78)
    bh_p = cv2.morphologyEx(gray_u8[py0:py1, px0:px1], cv2.MORPH_BLACKHAT, k3)
    pine_bh = ((bh_p > 12) & (gray_u8[py0:py1, px0:px1] < 135)).astype(np.uint8) * 255
    dark_lines[py0:py1, px0:px1] = cv2.bitwise_or(dark_lines[py0:py1, px0:px1], pine_bh)

    dark_lines[exclude_mask] = 0
    dark_lines[:6, :] = 0
    dark_lines[-6:, :] = 0
    dark_lines[:, :6] = 0
    dark_lines[:, -6:] = 0

    skel = zhang_suen_thin(dark_lines)
    chains = trace_chains_from_binary_edges(skel, min_len_px=7, max_chain_px=95)

    scored = []
    for ch in chains:
        vals = [float(gray_u8[y, x]) for x, y in ch]
        mean_g = float(np.mean(vals))
        w_imp = float(np.mean([float(weight_map[y, x]) for x, y in ch]))
        score = (len(ch) ** 1.1) * max(10.0, 180.0 - mean_g) * w_imp
        scored.append((score, mean_g, ch))
    scored.sort(key=lambda t: -t[0])

    strokes: list[dict[str, Any]] = []
    for _, mean_g, ch in scored:
        if len(strokes) >= max_strokes:
            break
        arr = np.asarray(ch, dtype=np.float32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(arr, 0.9, False).reshape(-1, 2)
        if len(approx) < 2:
            approx = np.asarray([ch[0], ch[-1]], dtype=np.float32)
        pts_mm = [[round(float(p[0] / PX_PER_MM), 2), round(float(p[1] / PX_PER_MM), 2)] for p in approx]

        cols = np.array([target_f32[y, x] for x, y in ch], dtype=np.float32)
        mean_col = np.percentile(cols, 35, axis=0)
        rgb = (
            float(np.clip(mean_col[0], 16.0, 138.0)),
            float(np.clip(mean_col[1], 15.0, 132.0)),
            float(np.clip(mean_col[2], 14.0, 124.0)),
        )
        base_w = float(np.clip(0.36 + (135.0 - mean_g) / 140.0 * 0.55, 0.34, 0.95))
        n_p = len(pts_mm)
        widths_mm = [
            round(max(0.32, base_w * (0.58 + 0.42 * math.sin(math.pi * i / max(1, n_p - 1)))), 2)
            for i in range(n_p)
        ]
        alpha_v = float(np.clip(0.62 + (130.0 - mean_g) / 150.0 * 0.24, 0.60, 0.86))

        gain, bbox, roi_after = eval_stroke_gain(
            canvas_f32, target_f32, weight_map, bright_mask, fiber_map,
            pts_mm, widths_mm, rgb, alpha_v, 0.22, "deep_sumi_ink", 0.10, over_dark_penalty=0.55,
        )
        if gain > 65.0:
            x0, y0, x1, y1 = bbox
            canvas_f32[y0:y1, x0:x1] = roi_after
            strokes.append({
                "layer": 4,
                "batch": "deep_sumi_ink",
                "palette_well": PALETTE_MAP["deep_sumi_ink"],
                "pts_mm": pts_mm,
                "widths_mm": widths_mm,
                "rgb": [round(rgb[0], 1), round(rgb[1], 1), round(rgb[2], 1)],
                "alpha": round(alpha_v, 3),
                "softness_px": 0.22,
                "dryness": 0.10,
                "press": 0.38,
                "precision": True,
            })
    return strokes


def zhang_suen_thin(binary_u8: np.ndarray) -> np.ndarray:
    """Fast vectorized Zhang-Suen thinning returning a clean 1-px connected skeleton (uint8 0/255)."""
    img = (binary_u8 > 0).astype(np.uint8)
    img = np.pad(img, 1, mode="constant", constant_values=0)
    while True:
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            c = img[1:-1, 1:-1]

            nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            tr = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (c == 1) & (nb >= 2) & (nb <= 6) & (tr == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (c == 1) & (nb >= 2) & (nb <= 6) & (tr == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return (img[1:-1, 1:-1] * 255).astype(np.uint8)


def trace_chains_from_binary_edges(
    edge_u8: np.ndarray,
    min_len_px: int = 2,
    max_chain_px: int = 55,
) -> list[list[tuple[int, int]]]:
    """Trace smooth connected curves from a 1-px thin binary skeleton."""
    ys, xs = np.nonzero(edge_u8)
    pts_set = set(zip(xs.tolist(), ys.tolist()))
    visited: set[tuple[int, int]] = set()
    nbrs8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]

    def _deg(p: tuple[int, int]) -> int:
        px, py = p
        return sum(1 for dx, dy in nbrs8 if (px + dx, py + dy) in pts_set)

    ordered_seeds = sorted(pts_set, key=lambda p: (_deg(p) != 1, p[1], p[0]))
    chains: list[list[tuple[int, int]]] = []

    for seed in ordered_seeds:
        if seed in visited:
            continue
        chain = [seed]
        visited.add(seed)
        cur = seed
        while len(chain) < max_chain_px:
            cx, cy = cur
            cands = [
                (cx + dx, cy + dy)
                for dx, dy in nbrs8
                if (cx + dx, cy + dy) in pts_set and (cx + dx, cy + dy) not in visited
            ]
            if not cands:
                break
            if len(chain) >= 2:
                vx = cx - chain[-2][0]
                vy = cy - chain[-2][1]
                cands.sort(key=lambda q: -((q[0] - cx) * vx + (q[1] - cy) * vy))
            nxt = cands[0]
            visited.add(nxt)
            chain.append(nxt)
            cur = nxt
        if len(chain) >= min_len_px:
            chains.append(chain)
    return chains


def extract_calligraphy_and_seals(
    canvas_f32: np.ndarray,
    target_u8: np.ndarray,
    fiber_map: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract razor-sharp top-left calligraphy (`深山藏古寺 / 雲深不知處 / 流水入幽林`)
    and BOTH authentic cinnabar seals (`阴文` upper solid chop + `阳文` lower hollow chop).
    """
    h, w = target_u8.shape[:2]

    # 1. Top-left calligraphy ROI
    cx1 = int(w * 0.135)
    cy1 = int(h * 0.28)
    roi_cal = target_u8[0:cy1, 0:cx1]
    gray_cal = cv2.cvtColor(roi_cal, cv2.COLOR_RGB2GRAY)
    cal_mask = (
        (gray_cal < 146)
        & ((roi_cal[:, :, 0].astype(np.int32) - roi_cal[:, :, 2].astype(np.int32)) < 40)
    ).astype(np.uint8) * 255
    cal_mask = cv2.morphologyEx(cal_mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

    dist = cv2.distanceTransform(cal_mask, cv2.DIST_L2, 5)
    skel = zhang_suen_thin(cal_mask)
    cal_chains = trace_chains_from_binary_edges(skel, min_len_px=2, max_chain_px=55)

    cal_strokes: list[dict[str, Any]] = []
    for ch in cal_chains:
        arr = np.asarray(ch, dtype=np.float32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(arr, 0.72, False).reshape(-1, 2)
        if len(approx) < 2:
            approx = np.asarray([ch[0], ch[-1]], dtype=np.float32)
        pts_mm = []
        widths_mm = []
        for px, py in approx:
            pts_mm.append([round(float(px) / PX_PER_MM, 2), round(float(py) / PX_PER_MM, 2)])
            r_px = float(dist[int(np.clip(round(py), 0, dist.shape[0] - 1)), int(np.clip(round(px), 0, dist.shape[1] - 1))])
            widths_mm.append(round(float(np.clip(r_px * 2.15 / PX_PER_MM, 0.40, 2.05)), 2))
        st = {
            "layer": 4,
            "batch": "deep_sumi_ink",
            "palette_well": PALETTE_MAP["deep_sumi_ink"],
            "pts_mm": pts_mm,
            "widths_mm": widths_mm,
            "rgb": [26.0, 23.0, 20.0],
            "alpha": 0.90,
            "softness_px": 0.28,
            "dryness": 0.08,
            "press": 0.38,
            "precision": True,
        }
        stamp_stroke_on_canvas(
            canvas_f32, st["pts_mm"], st["widths_mm"], st["rgb"], st["alpha"],
            softness_px=st["softness_px"], batch=st["batch"], fiber_map=fiber_map, dryness=st["dryness"],
        )
        cal_strokes.append(st)

    # Capture tiny calligraphy dots (`点 / 三点水`)
    n_cc, _, stats_cc, cents_cc = cv2.connectedComponentsWithStats(cal_mask)
    for lb in range(1, n_cc):
        area = int(stats_cc[lb, cv2.CC_STAT_AREA])
        if 4 <= area <= 26:
            cx_p, cy_p = float(cents_cc[lb, 0]), float(cents_cc[lb, 1])
            ix, iy = int(round(cx_p)), int(round(cy_p))
            if float(np.mean(canvas_f32[iy, ix])) > 145.0:
                r_mm = round(float(np.clip(math.sqrt(area / math.pi) * 2.0 / PX_PER_MM, 0.45, 1.1)), 2)
                st = {
                    "layer": 4,
                    "batch": "deep_sumi_ink",
                    "palette_well": PALETTE_MAP["deep_sumi_ink"],
                    "pts_mm": [
                        [round((cx_p - 0.8) / PX_PER_MM, 2), round((cy_p - 0.5) / PX_PER_MM, 2)],
                        [round((cx_p + 0.8) / PX_PER_MM, 2), round((cy_p + 0.5) / PX_PER_MM, 2)],
                    ],
                    "widths_mm": [r_mm, r_mm],
                    "rgb": [28.0, 25.0, 22.0],
                    "alpha": 0.88,
                    "softness_px": 0.28,
                    "dryness": 0.08,
                    "press": 0.35,
                    "precision": True,
                }
                stamp_stroke_on_canvas(
                    canvas_f32, st["pts_mm"], st["widths_mm"], st["rgb"], st["alpha"],
                    softness_px=st["softness_px"], batch=st["batch"], fiber_map=fiber_map, dryness=st["dryness"],
                )
                cal_strokes.append(st)

    # 2. BOTH Cinnabar Red Seals: upper solid `阴文` (scanline strokes respecting inner white glyph!)
    #    + lower hollow `阳文` (clean outer frame + thinned inner script)
    sx1 = int(w * 0.12)
    sy0 = int(h * 0.27)
    sy1 = int(h * 0.38)
    roi_seal = target_u8[sy0:sy1, 0:sx1]
    rr = roi_seal[:, :, 0].astype(np.int32)
    gg = roi_seal[:, :, 1].astype(np.int32)
    bb = roi_seal[:, :, 2].astype(np.int32)
    seal_raw = (((rr - gg) > 19) & ((rr - bb) > 23) & (rr > 105)).astype(np.uint8) * 255
    # 3x3 close keeps the upper `阴文` and lower `阳文` seals cleanly separated (never bridging the 8px gap!)
    seal_closed = cv2.morphologyEx(seal_raw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    n_s, _, stats_s, _ = cv2.connectedComponentsWithStats(seal_closed)
    seal_boxes = []
    for lb in range(1, n_s):
        bx, by, bw, bh, area = stats_s[lb]
        if area >= 220 and bw >= 18 and bh >= 18:
            seal_boxes.append((int(by), int(bx), int(bw), int(bh)))
    seal_boxes.sort(key=lambda t: t[0])

    seal_strokes: list[dict[str, Any]] = []
    seal_rgb = [176.0, 50.0, 42.0]

    for idx_s, (by, bx, bw, bh) in enumerate(seal_boxes[:2]):
        sub_mask = seal_raw[by : by + bh, bx : bx + bw]
        x0_mm = bx / PX_PER_MM
        y0_mm = (by + sy0) / PX_PER_MM
        x1_mm = (bx + bw) / PX_PER_MM
        y1_mm = (by + bh + sy0) / PX_PER_MM

        if idx_s == 0:
            # Upper `阴文` solid seal: crisp 0.46mm border + fine scanlines skipping inner white script voids!
            border_segs = [
                [[x0_mm + 0.25, y0_mm + 0.25], [x1_mm - 0.25, y0_mm + 0.25]],
                [[x1_mm - 0.25, y0_mm + 0.25], [x1_mm - 0.25, y1_mm - 0.25]],
                [[x1_mm - 0.25, y1_mm - 0.25], [x0_mm + 0.25, y1_mm - 0.25]],
                [[x0_mm + 0.25, y1_mm - 0.25], [x0_mm + 0.25, y0_mm + 0.25]],
            ]
            for seg in border_segs:
                st = {
                    "layer": 5, "batch": "cinnabar_seal", "palette_well": "vermilion",
                    "pts_mm": [[round(p[0], 2), round(p[1], 2)] for p in seg],
                    "widths_mm": [0.46, 0.46], "rgb": seal_rgb, "alpha": 0.90,
                    "softness_px": 0.20, "dryness": 0.10, "press": 0.36, "precision": True,
                }
                stamp_stroke_on_canvas(
                    canvas_f32, st["pts_mm"], st["widths_mm"], st["rgb"], st["alpha"],
                    softness_px=st["softness_px"], batch=st["batch"], fiber_map=fiber_map, dryness=st["dryness"],
                )
                seal_strokes.append(st)
            for row in range(3, bh - 2, 3):
                line = sub_mask[row, :] > 0
                in_run = False
                rx0 = 0
                for col in range(bw):
                    if line[col] and not in_run:
                        rx0 = col
                        in_run = True
                    elif (not line[col] or col == bw - 1) and in_run:
                        rx1 = col if not line[col] else col + 1
                        in_run = False
                        if rx1 - rx0 >= 2:
                            p0 = [round((bx + rx0 + 0.4) / PX_PER_MM, 2), round((by + sy0 + row) / PX_PER_MM, 2)]
                            p1 = [round((bx + rx1 - 0.4) / PX_PER_MM, 2), round((by + sy0 + row) / PX_PER_MM, 2)]
                            st = {
                                "layer": 5, "batch": "cinnabar_seal", "palette_well": "vermilion",
                                "pts_mm": [p0, p1], "widths_mm": [0.48, 0.48], "rgb": seal_rgb, "alpha": 0.88,
                                "softness_px": 0.20, "dryness": 0.12, "press": 0.36, "precision": True,
                            }
                            stamp_stroke_on_canvas(
                                canvas_f32, st["pts_mm"], st["widths_mm"], st["rgb"], st["alpha"],
                                softness_px=st["softness_px"], batch=st["batch"], fiber_map=fiber_map, dryness=st["dryness"],
                            )
                            seal_strokes.append(st)
        else:
            # Lower `阳文` hollow red frame seal: crisp square frame + delicate inner thinned script
            border_segs = [
                [[x0_mm + 0.22, y0_mm + 0.22], [x1_mm - 0.22, y0_mm + 0.22]],
                [[x1_mm - 0.22, y0_mm + 0.22], [x1_mm - 0.22, y1_mm - 0.22]],
                [[x1_mm - 0.22, y1_mm - 0.22], [x0_mm + 0.22, y1_mm - 0.22]],
                [[x0_mm + 0.22, y1_mm - 0.22], [x0_mm + 0.22, y0_mm + 0.22]],
            ]
            for seg in border_segs:
                st = {
                    "layer": 5, "batch": "cinnabar_seal", "palette_well": "vermilion",
                    "pts_mm": [[round(p[0], 2), round(p[1], 2)] for p in seg],
                    "widths_mm": [0.38, 0.38], "rgb": seal_rgb, "alpha": 0.86,
                    "softness_px": 0.18, "dryness": 0.10, "press": 0.34, "precision": True,
                }
                stamp_stroke_on_canvas(
                    canvas_f32, st["pts_mm"], st["widths_mm"], st["rgb"], st["alpha"],
                    softness_px=st["softness_px"], batch=st["batch"], fiber_map=fiber_map, dryness=st["dryness"],
                )
                seal_strokes.append(st)
            inner_mask = sub_mask.copy()
            inner_mask[:4, :] = 0; inner_mask[-4:, :] = 0; inner_mask[:, :4] = 0; inner_mask[:, -4:] = 0
            skel_s = zhang_suen_thin(inner_mask)
            chains_s = trace_chains_from_binary_edges(skel_s, min_len_px=2, max_chain_px=35)
            for ch in chains_s:
                arr = np.asarray(ch, dtype=np.float32).reshape(-1, 1, 2)
                approx = cv2.approxPolyDP(arr, 0.65, False).reshape(-1, 2)
                if len(approx) < 2:
                    approx = np.asarray([ch[0], ch[-1]], dtype=np.float32)
                pts_mm = [[round((float(px) + bx) / PX_PER_MM, 2), round((float(py) + by + sy0) / PX_PER_MM, 2)] for px, py in approx]
                st = {
                    "layer": 5, "batch": "cinnabar_seal", "palette_well": "vermilion",
                    "pts_mm": pts_mm, "widths_mm": [0.36] * len(pts_mm), "rgb": seal_rgb, "alpha": 0.84,
                    "softness_px": 0.18, "dryness": 0.10, "press": 0.34, "precision": True,
                }
                stamp_stroke_on_canvas(
                    canvas_f32, st["pts_mm"], st["widths_mm"], st["rgb"], st["alpha"],
                    softness_px=st["softness_px"], batch=st["batch"], fiber_map=fiber_map, dryness=st["dryness"],
                )
                seal_strokes.append(st)

    return cal_strokes, seal_strokes


def optimize_stroke_order(strokes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fast vectorized greedy nearest-neighbor + bounded 2-opt with stroke reversal."""
    n = len(strokes)
    if n <= 2:
        return strokes
    starts = np.array([s["pts_mm"][0] for s in strokes], dtype=np.float64)
    ends = np.array([s["pts_mm"][-1] for s in strokes], dtype=np.float64)
    used = np.zeros(n, dtype=bool)

    first = int(np.argmin(starts[:, 0] + starts[:, 1]))
    used[first] = True
    order_idx: list[tuple[int, bool]] = [(first, False)]
    cur_end = ends[first].copy()

    for _ in range(n - 1):
        rem = np.flatnonzero(~used)
        d0 = np.hypot(starts[rem, 0] - cur_end[0], starts[rem, 1] - cur_end[1])
        d1 = np.hypot(ends[rem, 0] - cur_end[0], ends[rem, 1] - cur_end[1])
        i0 = int(np.argmin(d0))
        i1 = int(np.argmin(d1))
        if d0[i0] <= d1[i1]:
            chosen = int(rem[i0])
            rev = False
            cur_end = ends[chosen]
        else:
            chosen = int(rem[i1])
            rev = True
            cur_end = starts[chosen]
        used[chosen] = True
        order_idx.append((chosen, rev))

    ordered: list[dict[str, Any]] = []
    for idx, rev in order_idx:
        st = strokes[idx]
        if rev:
            st = dict(st)
            st["pts_mm"] = list(reversed(st["pts_mm"]))
            st["widths_mm"] = list(reversed(st["widths_mm"]))
        ordered.append(st)

    for _ in range(2):
        improved = False
        for i in range(n - 2):
            p_i = ordered[i]["pts_mm"][-1]
            p_i1 = ordered[i + 1]["pts_mm"][0]
            c_i = math.hypot(p_i[0] - p_i1[0], p_i[1] - p_i1[1])
            for j in range(i + 2, min(n - 1, i + 28)):
                p_j = ordered[j]["pts_mm"][-1]
                p_j1 = ordered[j + 1]["pts_mm"][0]
                before = c_i + math.hypot(p_j[0] - p_j1[0], p_j[1] - p_j1[1])
                after = math.hypot(p_i[0] - p_j[0], p_i[1] - p_j[1]) + math.hypot(p_i1[0] - p_j1[0], p_i1[1] - p_j1[1])
                if after + 0.5 < before:
                    sub = ordered[i + 1 : j + 1]
                    sub_rev = []
                    for s in reversed(sub):
                        s2 = dict(s)
                        s2["pts_mm"] = list(reversed(s["pts_mm"]))
                        s2["widths_mm"] = list(reversed(s["widths_mm"]))
                        sub_rev.append(s2)
                    ordered[i + 1 : j + 1] = sub_rev
                    p_i1 = ordered[i + 1]["pts_mm"][0]
                    c_i = math.hypot(p_i[0] - p_i1[0], p_i[1] - p_i1[1])
                    improved = True
        if not improved:
            break
    return ordered


def main() -> None:
    t0 = time.monotonic()
    ref_bgr = cv2.imread(str(REF_PATH))
    assert ref_bgr is not None, f"Failed to load {REF_PATH}"
    ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
    target_u8 = cv2.resize(ref_rgb, (W_PX, H_PX), interpolation=cv2.INTER_CUBIC)
    target_f32 = target_u8.astype(np.float32)

    # Edge-preserving bilateral guide maps at 3 scales (keeps crisp mountain/temple/waterfall edges, smooths grain!)
    guide_l1 = cv2.bilateralFilter(target_u8, 15, 42, 42).astype(np.float32)
    guide_l2 = cv2.bilateralFilter(target_u8, 9, 32, 32).astype(np.float32)
    guide_l3 = cv2.bilateralFilter(target_u8, 5, 22, 22).astype(np.float32)

    exclude_cal_seal = np.zeros((H_PX, W_PX), dtype=bool)
    exclude_cal_seal[0 : int(H_PX * 0.39), 0 : int(W_PX * 0.135)] = True

    rng = np.random.default_rng(20261211)
    canvas_f32 = make_blank_xuan_paper(W_PX, H_PX).astype(np.float32)
    fiber_map = make_paper_fiber_grain(W_PX, H_PX)
    weight_map, bright_mask, edge_norm, dist_bright = build_importance_maps(target_f32)

    print(
        f"[Extract v5] Canvas {W_PX}x{H_PX} ({PX_PER_MM:.3f} px/mm) | "
        f"Blank Xuan PSNR={cv2.PSNR(target_u8, canvas_f32.astype(np.uint8)):.2f} dB",
        flush=True,
    )

    # Layer 1: FULL-CANVAS halo-free conservative light under-wash (`先淡后浓`, `dist_bright` width clamping!)
    l1 = generate_full_coverage_layer(
        canvas_f32, guide_l1, target_f32, weight_map, bright_mask, edge_norm, dist_bright, fiber_map,
        layer=1, grid_step=25, tangent_sigma=3.8,
        width_mm_range=(4.4, 9.6), alpha_val=0.33, softness_px=2.5, dryness=0.06,
        step_px=8.5, max_steps=19, color_tol=44.0, lum_ceil=211.0,
        tone_percentile=70.0, over_dark_penalty=2.5,
        max_strokes=1350, cell_err_thresh=8.5, min_gain=700.0,
        exclude_mask=exclude_cal_seal, rng=rng, press_val=0.72, shuffle_cells=True,
    )
    print(f"  -> Layer 1 (Full Light Wash):  {len(l1):4d} strokes | PSNR={cv2.PSNR(target_u8, np.clip(canvas_f32,0,255).astype(np.uint8)):.2f} dB", flush=True)

    # Layer 2: FULL-CANVAS mid-scale modeling & mineral color blocking (`中墨 / 石青绿 / 赭石`)
    l2 = generate_full_coverage_layer(
        canvas_f32, guide_l2, target_f32, weight_map, bright_mask, edge_norm, dist_bright, fiber_map,
        layer=2, grid_step=18, tangent_sigma=2.0,
        width_mm_range=(1.9, 4.4), alpha_val=0.46, softness_px=0.80, dryness=0.14,
        step_px=5.8, max_steps=16, color_tol=44.0, lum_ceil=210.0,
        tone_percentile=54.0, over_dark_penalty=1.6,
        max_strokes=1500, cell_err_thresh=10.5, min_gain=380.0,
        exclude_mask=exclude_cal_seal, rng=rng, press_val=0.58, shuffle_cells=True,
    )
    print(f"  -> Layer 2 (Full Mid Model):   {len(l2):4d} strokes | PSNR={cv2.PSNR(target_u8, np.clip(canvas_f32,0,255).astype(np.uint8)):.2f} dB", flush=True)

    # Layer 3: Fine directional cunfa striations, pine canopy clusters & waterfall ledges (`小笔细皴`)
    l3 = generate_full_coverage_layer(
        canvas_f32, guide_l3, target_f32, weight_map, bright_mask, edge_norm, dist_bright, fiber_map,
        layer=3, grid_step=11, tangent_sigma=1.1,
        width_mm_range=(0.95, 2.20), alpha_val=0.58, softness_px=0.38, dryness=0.18,
        step_px=3.8, max_steps=15, color_tol=46.0, lum_ceil=212.0,
        tone_percentile=42.0, over_dark_penalty=0.95,
        max_strokes=1750, cell_err_thresh=11.0, min_gain=150.0,
        exclude_mask=exclude_cal_seal, rng=rng, press_val=0.46, shuffle_cells=True,
    )
    print(f"  -> Layer 3 (Fine Cunfa):       {len(l3):4d} strokes | PSNR={cv2.PSNR(target_u8, np.clip(canvas_f32,0,255).astype(np.uint8)):.2f} dB", flush=True)

    # Layer 4a: Gain-verified crisp ink structural contours (temple roof/pagoda, pine branches, cliff cracks!)
    l4_contours = extract_gain_verified_ink_contours(
        canvas_f32, target_u8, weight_map, bright_mask, fiber_map, exclude_cal_seal, max_strokes=680,
    )
    print(f"  -> Layer 4a (Dark Contours):   {len(l4_contours):4d} strokes | PSNR={cv2.PSNR(target_u8, np.clip(canvas_f32,0,255).astype(np.uint8)):.2f} dB", flush=True)

    # Layer 4b: Full-canvas crisp fine detail & focal accents (`狼毫精勾`)
    l4_fine = generate_full_coverage_layer(
        canvas_f32, target_f32, target_f32, weight_map, bright_mask, edge_norm, dist_bright, fiber_map,
        layer=4, grid_step=8, tangent_sigma=0.75,
        width_mm_range=(0.42, 1.05), alpha_val=0.70, softness_px=0.22, dryness=0.12,
        step_px=2.6, max_steps=12, color_tol=52.0, lum_ceil=212.0,
        tone_percentile=32.0, over_dark_penalty=0.60,
        max_strokes=1350, cell_err_thresh=12.0, min_gain=70.0,
        exclude_mask=exclude_cal_seal, rng=rng, press_val=0.38, shuffle_cells=False,
    )
    print(f"  -> Layer 4b (Fine Accents):    {len(l4_fine):4d} strokes | PSNR={cv2.PSNR(target_u8, np.clip(canvas_f32,0,255).astype(np.uint8)):.2f} dB", flush=True)

    # Layer 4c: Dedicated Surgical Landmark Passes (Ancient Temple/Pagoda, Pine, Waterfall, Distant Ridges)
    landmark_specs = [
        ("temple_pagoda", (int(W_PX * 0.57), int(H_PX * 0.21), int(W_PX * 0.82), int(H_PX * 0.56)), 4, 340, (0.30, 0.65)),
        ("gnarled_pine", (5, int(H_PX * 0.36), int(W_PX * 0.54), int(H_PX * 0.82)), 5, 360, (0.32, 0.72)),
        ("waterfall_rocks", (int(W_PX * 0.44), int(H_PX * 0.38), int(W_PX * 0.98), int(H_PX * 0.98)), 5, 260, (0.36, 0.78)),
        ("distant_ridges", (int(W_PX * 0.12), 5, int(W_PX * 0.98), int(H_PX * 0.42)), 6, 180, (0.36, 0.78)),
    ]
    l4_lm: list[dict[str, Any]] = []
    for lname, roi_b, gstep, quota, wrange in landmark_specs:
        sub_s = generate_full_coverage_layer(
            canvas_f32, target_f32, target_f32, weight_map, bright_mask, edge_norm, dist_bright, fiber_map,
            layer=4, grid_step=gstep, tangent_sigma=0.65,
            width_mm_range=wrange, alpha_val=0.76, softness_px=0.16, dryness=0.10,
            step_px=2.2, max_steps=10, color_tol=54.0, lum_ceil=210.0,
            tone_percentile=28.0, over_dark_penalty=0.55,
            max_strokes=quota, cell_err_thresh=11.5, min_gain=35.0,
            exclude_mask=exclude_cal_seal, rng=rng, roi_bounds=roi_b, press_val=0.36,
            shuffle_cells=False, precision_flag=True,
        )
        l4_lm.extend(sub_s)
        print(f"    * Landmark {lname:16s}: +{len(sub_s):3d} strokes", flush=True)
    print(f"  -> Layer 4c (Landmarks total): {len(l4_lm):4d} strokes | PSNR={cv2.PSNR(target_u8, np.clip(canvas_f32,0,255).astype(np.uint8)):.2f} dB", flush=True)

    # Layer 4d & 5: High-Resolution Zhang-Suen Calligraphy & Authentic Dual Cinnabar Seals
    cal_strokes, seal_strokes = extract_calligraphy_and_seals(canvas_f32, target_u8, fiber_map)
    print(f"  -> Calligraphy: {len(cal_strokes)} strokes | Dual Cinnabar Seals: {len(seal_strokes)} strokes", flush=True)

    batch_order = [
        (1, "pale_mist_ink", "Layer 1: Distant Mist Wash (淡墨渲染)"),
        (1, "mineral_green", "Layer 1: Mineral Celadon Wash (青绿渲染)"),
        (1, "burnt_ochre", "Layer 1: Warm Ochre Cliff Wash (赭石渲染)"),
        (2, "mineral_green", "Layer 2: Mineral Green Slopes (石青绿设色)"),
        (2, "burnt_ochre", "Layer 2: Ochre Rock Facets (赭石岩面)"),
        (2, "mid_sumi_ink", "Layer 2: Mid-Ink Mountain Modeling (中墨塑形)"),
        (3, "mineral_green", "Layer 3: Fine Celadon Accents (青绿细染)"),
        (3, "burnt_ochre", "Layer 3: Fine Ochre & Autumn Leaves (赭石细皴)"),
        (3, "mid_sumi_ink", "Layer 3: Fine Sumi Cunfa & Ripples (小笔细皴)"),
        (4, "mineral_green", "Layer 4: Crisp Celadon Highlights (青绿点苔)"),
        (4, "burnt_ochre", "Layer 4: Crisp Autumn Foliage Touches (赭石点叶)"),
        (4, "deep_sumi_ink", "Layer 4: Deep-Ink Pine, Temple, Pagoda & Calligraphy (焦墨精勾与题款)"),
        (5, "cinnabar_seal", "Layer 5: Dual Cinnabar Artist Seals (双朱砂印章)"),
    ]

    all_raw = l1 + l2 + l3 + l4_contours + l4_fine + l4_lm + cal_strokes + seal_strokes
    final_batches: list[dict[str, Any]] = []
    ordered_all: list[dict[str, Any]] = []
    cal_ids = {id(s) for s in cal_strokes}

    for layer_id, batch_name, title in batch_order:
        sub = [s for s in all_raw if s["layer"] == layer_id and s["batch"] == batch_name]
        if not sub:
            continue
        if layer_id == 4 and batch_name == "deep_sumi_ink":
            non_cal = [s for s in sub if id(s) not in cal_ids]
            sub_opt = optimize_stroke_order(non_cal) + optimize_stroke_order(cal_strokes)
        else:
            sub_opt = optimize_stroke_order(sub)
        ordered_all.extend(sub_opt)
        final_batches.append({
            "layer": layer_id,
            "batch": batch_name,
            "title": title,
            "palette_well": PALETTE_MAP[batch_name],
            "count": len(sub_opt),
        })

    # Re-render honest preview strictly from fresh blank Xuan paper in final execution order
    honest_canvas = make_blank_xuan_paper(W_PX, H_PX).astype(np.float32)
    for st in ordered_all:
        stamp_stroke_on_canvas(
            honest_canvas,
            st["pts_mm"],
            st["widths_mm"],
            st["rgb"],
            st["alpha"],
            softness_px=st["softness_px"],
            batch=st["batch"],
            fiber_map=fiber_map,
            dryness=st.get("dryness", 0.0),
        )

    honest_u8 = np.clip(honest_canvas, 0, 255).astype(np.uint8)
    psnr = float(cv2.PSNR(target_u8, honest_u8))
    cv2.imwrite(str(PREVIEW_PNG), cv2.cvtColor(honest_u8, cv2.COLOR_RGB2BGR))

    payload = {
        "title": "深山藏古寺",
        "version": "v5_halo_free_5scale_master",
        "canvas_w_mm": CANVAS_W_MM,
        "canvas_h_mm": CANVAS_H_MM,
        "w_px": W_PX,
        "h_px": H_PX,
        "px_per_mm": round(PX_PER_MM, 6),
        "total_strokes": len(ordered_all),
        "preview_psnr_db": round(psnr, 2),
        "batches": final_batches,
        "strokes": ordered_all,
    }
    STROKES_JSON.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Extract v5 DONE] {len(ordered_all)} strokes across {len(final_batches)} batches | "
        f"Honest Blank-Paper Preview PSNR = {psnr:.2f} dB | time = {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    for b in final_batches:
        print(f"  - {b['title']}: {b['count']} strokes (well={b['palette_well']})", flush=True)


if __name__ == "__main__":
    main()
