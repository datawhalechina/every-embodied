"""4 號圓頭水彩筆（Da Vinci #4）模擬渲染器 + 筆觸記錄。

每一筆 Stroke 都是機器人可以執行的資料：
  pts   : 筆尖中線 [(x_mm, y_mm), ...]，原點在書籤左上角
  press : 每個點的下壓程度 0..1（之後按實測標定換算成 Z 下壓 mm）
  paint : 顏料 key，tone：濃 / 中 / 淡 / 極淡 (對應不同稀釋碟)
  dip   : 這一筆之前是否回碟蘸色
渲染只是為了預覽效果，物理參數（筆寬曲線、顏色）需要用實機色卡校正。
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PX = 16                 # 每 mm 像素數
HANZI = Path(__file__).parent / "hanzi"

# 顏料滿濃度時的透射色 (0..1)。Ecoline 透明染料，預覽近似值。
PAINT = {
    "sepia":   ("440 深烏賊墨", (0.25, 0.18, 0.13)),
    "scarlet": ("334 猩紅",     (0.87, 0.17, 0.12)),
    "violet":  ("507 紫群青",   (0.30, 0.25, 0.64)),
    "sky":     ("578 天藍青",   (0.08, 0.60, 0.84)),
    "bronze":  ("657 青銅綠",   (0.40, 0.47, 0.17)),
    "lemon":   ("205 檸檬黃",   (0.99, 0.88, 0.16)),
}
TONE = {"dense": 0.95, "mid": 0.62, "pale": 0.34, "faint": 0.18}   # 原液 / 1:1 / 1:3 / 1:7 加水


def brush_width(p):
    """4 號圓頭：輕觸筆尖約 0.35mm，壓到肚約 4.7mm。"""
    return 0.35 + 4.4 * p


@dataclass
class Stroke:
    pts: list
    press: list
    paint: str
    tone: str = "dense"
    dip: bool = True
    soft: float = 0.0          # 0 = 乾紙清晰邊；>0 = 濕中濕暈開程度
    reach: float = 70.0        # 一次蘸色能畫多長 (mm)，越短越容易出飛白
    load: float = 1.0          # 起筆時筆裡的墨量
    tag: str = ""              # 屬於哪個素材（組合用）
    solid: bool = False        # 骨架筆（竹竿、梅枝等）：植物避讓分區時不刪


# ---------------------------------------------------------------- 幾何
def chaikin(pts, n=2):
    pts = [tuple(p) for p in pts]
    for _ in range(n):
        if len(pts) < 3:
            break
        out = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            out += [(0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]),
                    (0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1])]
        out.append(pts[-1])
        pts = out
    return pts


def resample(pts, step=0.08):
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return pts[:1], np.array([0.0])
    n = max(2, int(s[-1] / step) + 1)
    si = np.linspace(0, s[-1], n)
    return np.stack([np.interp(si, s, pts[:, 0]), np.interp(si, s, pts[:, 1])], 1), si


def cubic(p0, p1, p2, p3, n=30):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = map(np.asarray, (p0, p1, p2, p3))
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3).tolist()


def quad(p0, p1, p2, n=24):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    return ((1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2).tolist()


def polar(p, deg, r):
    a = math.radians(deg)
    return (p[0] + r * math.cos(a), p[1] + r * math.sin(a))


# ---------------------------------------------------------------- 壓力曲線
def prof_leaf(peak=0.7, at=0.3, p0=0.1, tip=1.4):
    """竹葉/蘭葉：入筆輕 → 迅速按下 → 慢慢提筆出尖。"""
    def f(t):
        if t < at:
            return p0 + (peak - p0) * math.sin(math.pi / 2 * t / at)
        return peak * max(0.0, math.cos(math.pi / 2 * min(1.0, (t - at) / (1 - at)))) ** tip
    return f


def prof_bone(base=0.8, bulge=0.2):
    """竹竿一節：兩端略重（藏鋒頓筆），中段勻。"""
    return lambda t: min(1.0, base * (1 + bulge * abs(2 * t - 1) ** 4))


def prof_line(p_start, p_end, tail=0.0):
    def f(t):
        p = p_start + (p_end - p_start) * t
        if tail and t > 1 - tail:
            p *= max(0.05, (1 - t) / tail)
        return p
    return f


def make(pts, prof, paint, n=None, **kw):
    pts = chaikin(pts, 2) if len(pts) > 2 else list(pts)
    if len(pts) == 2:
        pts = [tuple(np.array(pts[0]) + (np.array(pts[1]) - pts[0]) * t) for t in np.linspace(0, 1, 12)]
    k = len(pts) - 1
    press = [round(prof(i / k), 3) for i in range(k + 1)]
    return Stroke([(round(x, 2), round(y, 2)) for x, y in pts], press, paint, **kw)


# ---------------------------------------------------------------- 渲染
def _smooth(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0.1 else a


class Canvas:
    def __init__(self, w_mm, h_mm, paper=(0.955, 0.93, 0.875), seed=1):
        self.w_mm, self.h_mm = w_mm, h_mm
        self.W, self.H = int(w_mm * PX), int(h_mm * PX)
        rng = np.random.default_rng(seed)
        def noise(scale):
            n = rng.random((self.H // scale + 3, self.W // scale + 3)).astype(np.float32)
            return cv2.resize(n, (self.W, self.H), interpolation=cv2.INTER_CUBIC)[: self.H, : self.W]
        self.grain = (0.5 * noise(2) + 0.3 * noise(5) + 0.2 * noise(14)) - 0.5      # 紙紋
        self.edge_n = (0.6 * noise(6) + 0.4 * noise(18)) - 0.5                      # 水痕邊緣
        self.flow = (0.5 * noise(30) + 0.5 * noise(70)) - 0.5                       # 顏料沉積不均
        base = rng.random((self.H, self.W)).astype(np.float32)
        self.streak = {}
        for ang in range(0, 180, 15):                                               # 飛白絲紋
            k = np.zeros((41, 41), np.float32)
            c = 20
            dx, dy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            cv2.line(k, (int(c - dx * 20), int(c - dy * 20)), (int(c + dx * 20), int(c + dy * 20)), 1.0, 1)
            s = cv2.filter2D(base, -1, k / k.sum())
            self.streak[ang] = (s - s.mean()) / (s.std() + 1e-6)
        self.img = np.ones((self.H, self.W, 3), np.float32) * np.array(paper, np.float32)
        self.img *= (1 + 0.035 * self.grain[..., None])
        self.strokes = []

    def paint(self, st: Stroke):
        self.strokes.append(st)
        pts, s = resample(st.pts, 0.06)
        press = np.interp(s, np.linspace(0, s[-1] if s[-1] > 0 else 1, len(st.press)), st.press)
        widths = brush_width(press)
        pad = widths.max() + 2 + st.soft * 3
        x0 = max(0, int((pts[:, 0].min() - pad) * PX)); x1 = min(self.W, int((pts[:, 0].max() + pad) * PX))
        y0 = max(0, int((pts[:, 1].min() - pad) * PX)); y1 = min(self.H, int((pts[:, 1].max() + pad) * PX))
        if x1 <= x0 or y1 <= y0:
            return
        h, w = y1 - y0, x1 - x0
        mask = np.zeros((h, w), np.float32)
        smap = np.zeros((h, w), np.float32)
        for (x, y), wd, si in zip(pts, widths, s):
            c = (int(round((x * PX - x0) * 16)), int(round((y * PX - y0) * 16)))
            r = max(1, int(round(wd / 2 * PX * 16)))
            cv2.circle(mask, c, r, 1.0, -1, cv2.LINE_AA, 4)
            cv2.circle(smap, c, r, float(si), -1, cv2.LINE_8, 4)
        sl = (slice(y0, y1), slice(x0, x1))
        # 有機邊緣
        m = _smooth(mask, 0.9 + st.soft * PX * 0.9)
        support = np.clip(m * 12, 0, 1)                     # 只在筆觸附近有顏料，避免整個外框被染色
        m = np.clip((m + 0.22 * self.edge_n[sl] / (1 + 1.5 * st.soft) - 0.5) * (3.0 / (1 + 2 * st.soft)) + 0.5, 0, 1) * support
        # 墨量：越畫越乾 → 飛白
        load = np.clip(st.load - smap / st.reach, 0, 1)
        dry = np.clip((0.45 - load) / 0.45, 0, 1) * (mask > 0.01)
        if dry.max() > 0:
            d = np.asarray(st.pts[-1]) - np.asarray(st.pts[0])
            ang = int(round(math.degrees(math.atan2(d[1], d[0])) % 180 / 15)) * 15 % 180
            stk = self.streak[ang][sl]
            keep = np.clip((stk - (dry * 2.6 - 1.3)) * 2.0, 0, 1)
            m = m * (1 - dry + dry * keep)
        # 邊緣積色（水彩乾後邊緣深）
        inner = _smooth(m, 0.35 * PX * (1 + st.soft))
        edge = np.clip(m - inner, 0, 1)
        dens = m * TONE[st.tone] * (0.72 + 0.28 * load)
        dens *= (1 + 1.3 * max(0.0, 1 - 1.6 * st.soft) * edge) * (1 + 0.35 * self.flow[sl]) * (1 + 0.18 * self.grain[sl])
        dens = np.clip(dens, 0, 1)[..., None]
        col = np.array(PAINT[st.paint][1], np.float32)
        self.img[sl] *= 1 - dens * (1 - col)

    def seal(self, x, y, size, text, font_path="/usr/share/fonts/truetype/arphic-bkai00mp/bkai00mp.ttf"):
        """印章是觀眾手蓋的，不是機器人軌跡；這裡只做預覽。"""
        from PIL import Image, ImageDraw, ImageFont
        S = int(size * PX)
        im = Image.new("L", (S, S), 0)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.08), fill=255)
        f = ImageFont.truetype(font_path, int(S * 0.78))
        d.text((S * 0.11, S * 0.05), text, font=f, fill=0)
        a = np.asarray(im, np.float32) / 255
        a *= np.clip(0.85 + 0.4 * self.grain[: S, : S] + 0.3 * self.edge_n[: S, : S], 0, 1)
        sl = (slice(int(y * PX), int(y * PX) + S), slice(int(x * PX), int(x * PX) + S))
        self.img[sl] *= 1 - 0.85 * a[..., None] * (1 - np.array((0.78, 0.13, 0.1), np.float32))

    def frame(self, inset=3.5, color=(0.78, 0.70, 0.55)):
        """預印邊框（非機器人繪製）。"""
        c = tuple(float(v) for v in color)
        img = (self.img * 255).astype(np.uint8)
        cv2.rectangle(img, (int(inset * PX), int(inset * PX)), (int((self.w_mm - inset) * PX), int((self.h_mm - inset) * PX)),
                      tuple(int(v * 255) for v in c), max(1, int(0.25 * PX)), cv2.LINE_AA)
        self.img = img.astype(np.float32) / 255

    def guides(self, hole=None, clamp=0.0, hole_r=2.0, box=None):
        """書籤內芯的參考：頂部掛繩孔、底部夾子壓住的區域、畫框（預覽用，非機器人繪製）。"""
        img = (self.img * 255).astype(np.uint8)
        if box:
            x0, y0, x1, y1 = (int(round(v * PX)) for v in box)
            dash, col, th = int(1.2 * PX), (205, 192, 170), max(1, PX // 12)
            for x in range(x0, x1, 2 * dash):
                for y in (y0, y1):
                    cv2.line(img, (x, y), (min(x1, x + dash), y), col, th, cv2.LINE_AA)
            for y in range(y0, y1, 2 * dash):
                for x in (x0, x1):
                    cv2.line(img, (x, y), (x, min(y1, y + dash)), col, th, cv2.LINE_AA)
        if clamp:
            y0 = int((self.h_mm - clamp) * PX)
            band = img[y0:].astype(np.float32)
            img[y0:] = (band * np.array((0.93, 0.92, 0.90))).astype(np.uint8)
            for x in range(0, self.W, int(1.6 * PX)):                   # 虛線：夾子上緣
                cv2.line(img, (x, y0), (min(self.W, x + int(0.8 * PX)), y0), (178, 165, 145), max(1, PX // 10),
                         cv2.LINE_AA)
        if hole:
            c = (int(hole[0] * PX), int(hole[1] * PX))
            cv2.circle(img, c, int(hole_r * PX), (222, 214, 200), -1, cv2.LINE_AA)
            cv2.circle(img, c, int(hole_r * PX), (170, 155, 132), max(1, PX // 8), cv2.LINE_AA)
        self.img = img.astype(np.float32) / 255

    def save(self, path, scale=1.0):
        img = np.clip(self.img * 255, 0, 255).astype(np.uint8)[..., ::-1]
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(path), img)

    def export(self, path):
        data = [{"tag": s.tag, "paint": s.paint, "tone": s.tone, "dip": s.dip,
                 "pts": s.pts, "press": s.press} for s in self.strokes]
        Path(path).write_text(json.dumps(data, ensure_ascii=False))


# ---------------------------------------------------------------- 書法
def glyph(char, x, y, size, paint="sepia", tone="dense", weight=1.0, tag="text"):
    """用 Make Me a Hanzi / hanzi-writer 的筆畫中線（medians）生成毛筆字軌跡。"""
    d = json.loads((HANZI / f"{char}.json").read_text())
    out = []
    for i, med in enumerate(d["medians"]):
        pts = [(x + px / 1024 * size, y + (900 - py) / 1024 * size) for px, py in med]
        pts = chaikin(pts, 3)
        L = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        v = np.asarray(pts[-1]) - np.asarray(pts[0])
        falling_left = v[0] < -0.25 * L and v[1] > 0          # 撇：收筆出鋒
        falling_right = v[0] > 0.3 * L and v[1] > 0.3 * L     # 捺：先重後出鋒
        if L < size * 0.12:                                   # 點
            prof = prof_leaf(0.30 * weight, 0.45, 0.08, 0.8)
        elif falling_left:
            prof = prof_line(0.26 * weight, 0.10 * weight, tail=0.35)
        elif falling_right:
            prof = lambda t, w=weight: (0.14 + 0.22 * t) * w if t < 0.8 else 0.36 * w * max(0.08, (1 - t) / 0.2)
        else:
            prof = lambda t, w=weight: w * (0.27 if t < 0.08 else (0.18 if t < 0.88 else 0.25 - 0.15 * (t - 0.88) / 0.12))
        out.append(make(pts, prof, paint, tone=tone, dip=(i % 4 == 0), reach=55, tag=tag))
    return out
