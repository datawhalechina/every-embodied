"""三種新構圖的示意圖：山水立軸 / 清供 / 窗景，各兩張。

注意：這些是舊 80 x 155 版面的示意稿（座標都是手寫的），整個模組在 layout.LEGACY 下運行；
現行書籤 54.5 x 173 的出圖走 catalog.py。

  python3 styles.py      → out/style_山水.png、out/style_清供.png、out/style_窗景.png
"""
import math
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

import elements as E
import elements_more as M
import hero as H
import layout as LY
from catalog import OUT, PAINT_ORDER, TONE_ORDER, sheet, to_img
from functools import partial
from elements_more import dab, dot, ellipse, line
from elements_more import fill_poly as _fill_poly

fill_poly = partial(_fill_poly, rows_per_dip=99)
from painter import Canvas, cubic, make, polar, prof_leaf, prof_line, quad


# ================================================================ 工具
@contextmanager
def no_zones():
    """借用現有植物時，暫時關掉分區避讓。"""
    with LY.use(replace(LY.get(), zones=False)):
        yield


def legacy(fn):
    """示意稿都按舊 80 x 155 版面生成。"""
    def wrap(*a, **kw):
        with LY.use(LY.LEGACY):
            return fn(*a, **kw)
    wrap.__name__, wrap.__doc__ = fn.__name__, fn.__doc__
    return wrap


def place(strokes, src, dst, s=1.0, mirror=False):
    """把素材以 src 點為錨，縮放 s 後放到 dst；筆壓隨尺寸適度變細。"""
    out = []
    k = 0.45 + 0.55 * s
    for st in strokes:
        pts = []
        for x, y in st.pts:
            dx = (x - src[0]) * s
            pts.append((round(dst[0] + (-dx if mirror else dx), 2), round(dst[1] + (y - src[1]) * s, 2)))
        out.append(replace(st, pts=pts, press=[round(min(1.0, p * k), 3) for p in st.press]))
    return out


def clip(strokes, inside):
    """只保留落在 inside(p) 為真的部分（窗框裁切）。"""
    out = []
    for st in strokes:
        run_p, run_w = [], []
        for p, w in zip(st.pts, st.press):
            if inside(p):
                run_p.append(p)
                run_w.append(w)
            else:
                if len(run_p) >= 2:
                    out.append(replace(st, pts=run_p, press=run_w))
                run_p, run_w = [], []
        if len(run_p) >= 2:
            out.append(replace(st, pts=run_p, press=run_w))
    return out


def order(strokes, first=()):
    rest = sorted(strokes, key=lambda s: (PAINT_ORDER.index(s.paint), TONE_ORDER[s.tone]))
    seq = list(first) + rest
    prev = None
    for st in seq:
        if st.paint != prev:
            st.dip = True
        prev = st.paint
    return seq


def paint_all(seq, seal=None, seed=1):
    cv = Canvas(80, 155, seed=seed)
    cv.frame()
    for st in seq:
        cv.paint(st)
    if seal:
        cv.seal(*seal)
    return cv


def mountain(ridge, base_y, paint, body="faint", top="pale", band=4.5, dots=0):
    """沒骨山：豎向濕筆平塗山體（極淡），山脊下再壓一道淡色帶，上實下虛。"""
    poly = ridge + [(ridge[-1][0], base_y), (ridge[0][0], base_y)]
    out = fill_poly(poly, angle=90, spacing=2.0, p=0.5, paint=paint, tone=body, soft=1.2)
    bandp = ridge + [(x, y + band) for x, y in ridge[::-1]]
    out += fill_poly(bandp, angle=90, spacing=1.8, p=0.4, paint=paint, tone=top, soft=1.0)
    rng = np.random.default_rng(int(ridge[0][0] * 7 + base_y))
    for _ in range(dots):
        i = int(rng.integers(1, len(ridge) - 1))
        x, y = ridge[i]
        out.append(dot((x + rng.uniform(-1, 1), y + rng.uniform(0.8, 2.5)), 0.16, "sepia", "mid", dip=False))
    return out


def ridge(points, n=40):
    """控制點 → 平滑山脊。"""
    xs = np.array([p[0] for p in points]); ys = np.array([p[1] for p in points])
    xi = np.linspace(xs[0], xs[-1], n)
    yi = np.interp(xi, xs, ys)
    k = np.array([1, 2, 3, 2, 1], float); k /= k.sum()
    yi = np.convolve(np.pad(yi, 2, mode="edge"), k, mode="valid")
    return [(float(x), float(y)) for x, y in zip(xi, yi)]


# ================================================================ 點景人物（每個 6–12 筆）
def figure_seated(c, s=1.0, robe="sky"):
    """坐看湖山的人：背影，一點頭、兩筆袍身、淡彩袍。"""
    x, y = c
    robe_poly = [(x - 2.6 * s, y), (x - 1.6 * s, y - 3.0 * s), (x, y - 3.9 * s), (x + 1.4 * s, y - 3.0 * s),
                 (x + 2.4 * s, y)]
    out = fill_poly(robe_poly, 90, 1.0, 0.25, robe, "pale", 0.3, inset=0.2)
    out += [dot((x, y - 4.9 * s), 0.34 * s),
            dot((x + 0.1, y - 5.7 * s), 0.18 * s),
            make([(x - 0.3, y - 4.0 * s), (x - 1.7 * s, y - 2.6 * s), (x - 2.7 * s, y)], prof_line(0.12, 0.08),
                 "sepia", dip=False),
            make([(x + 0.3, y - 4.0 * s), (x + 1.5 * s, y - 2.8 * s), (x + 2.5 * s, y)], prof_line(0.1, 0.07),
                 "sepia", dip=False),
            line([(x - 2.8 * s, y + 0.1), (x + 2.6 * s, y + 0.1)], 0.08, 0.06, dip=False)]
    return out


def figure_umbrella(c, s=1.0):
    """撐紅傘的行人：側身向左走。"""
    x, y = c
    top = (x + 0.4 * s, y - 9.0 * s)
    dome = ellipse((top[0], top[1] + 1.6 * s), 3.6 * s, 1.9 * s, 180, 360, 0, 14)
    out = fill_poly(dome + [(top[0] + 3.6 * s, top[1] + 1.6 * s)], 0, 0.9, 0.2, "scarlet", "mid", 0.2, inset=0.1)
    out += [make(dome, prof_line(0.08, 0.08), "sepia", dip=False),
            line([(top[0], top[1] - 0.6 * s), (top[0], top[1] + 4.4 * s)], 0.06, 0.06, dip=False),
            dot((x, y - 5.9 * s), 0.3 * s),
            make([(x, y - 5.2 * s), (x - 1.1 * s, y - 2.6 * s), (x - 1.8 * s, y)], prof_line(0.12, 0.08), "sepia",
                 dip=False),
            make([(x + 0.2, y - 5.2 * s), (x + 1.2 * s, y - 2.6 * s), (x + 1.2 * s, y)], prof_line(0.1, 0.07),
                 "sepia", dip=False),
            line([(x - 0.6 * s, y), (x - 1.4 * s, y + 1.2 * s)], 0.06, 0.05, dip=False),
            line([(x + 0.6 * s, y), (x + 1.2 * s, y + 1.2 * s)], 0.06, 0.05, dip=False)]
    return out


def figure_boatman(c, s=1.0):
    """船頭戴斗笠、撐篙的人。"""
    x, y = c
    out = [make([(x - 2.0 * s, y - 6.2 * s), (x, y - 7.6 * s), (x + 2.0 * s, y - 6.2 * s)], prof_line(0.18, 0.18),
                "sepia", dip=True),
           make([(x - 1.6 * s, y - 6.3 * s), (x + 1.6 * s, y - 6.3 * s)], prof_line(0.12, 0.12), "sepia", dip=False),
           make([(x, y - 6.0 * s), (x - 0.5 * s, y - 3.0 * s), (x - 0.8 * s, y)], prof_line(0.22, 0.14), "sepia",
                dip=False),
           line([(x + 0.5 * s, y), (x + 0.2 * s, y - 3.0 * s)], 0.08, 0.06, dip=False),
           line([(x + 4.5 * s, y - 11 * s), (x - 3.5 * s, y + 6 * s)], 0.07, 0.04, dip=False)]
    return out


# ================================================================ 清供：器與案上物
def vessel(profile, cx, top_y, s, paint, tone, outline="mid"):
    """以右半邊輪廓生成對稱器形：濕筆平塗 + 兩側勾線 + 口沿、底足。"""
    R = [(cx + px * s, top_y + py * s) for px, py in profile]
    L = [(cx - px * s, top_y + py * s) for px, py in profile]
    out = fill_poly(R + L[::-1], 0, 2.0, 0.45, paint, tone, 0.6, inset=0.5)
    out.append(make(L, prof_line(0.14, 0.1), "sepia", tone=outline, dip=True))
    out.append(make(R, prof_line(0.1, 0.14), "sepia", tone=outline, dip=False))
    out.append(make(ellipse((cx, top_y + profile[0][1] * s), profile[0][0] * s, 0.6 * s, 0, 360, 0, 14),
                    prof_line(0.07, 0.07), "sepia", tone=outline, dip=False))
    out.append(line([L[-1], R[-1]], 0.12, 0.12, "sepia", outline, dip=False))
    return out, L, R


MEIPING = [(1.6, 0), (1.8, 1.5), (5.5, 4.5), (8.0, 8.5), (8.6, 13), (8.0, 20), (6.6, 30), (5.4, 40), (5.2, 46)]
POT = [(4.2, 0), (4.4, 1.6), (8.5, 5), (10.8, 10), (11.0, 15), (9.8, 21), (7.6, 25.5), (6.8, 26.5)]


def persimmon(c, r=5.0, back=False):
    """柿子：檸檬黃打底 + 淡猩紅疊染成橙；墨色四瓣蒂。"""
    body = ellipse(c, r, r * 0.8, 0, 360, 0, 28)
    out = fill_poly(body, 0, 1.9, 0.45, "lemon", "dense", 0.5, inset=0.3)
    out += fill_poly(body, 0, 1.9, 0.45, "scarlet", "pale" if back else "mid", 0.6, inset=0.4)
    out.append(make(ellipse(c, r, r * 0.8, 20, 160, 0, 12), prof_leaf(0.2, 0.5, 0.05), "scarlet", tone="mid",
                    soft=0.4, dip=False))
    top = (c[0], c[1] - r * 0.75)
    for k, a in enumerate((-160, -20, -70, -115)):
        out.append(make([top, polar(top, a, 2.4)], prof_leaf(0.42, 0.4, 0.15, 0.9), "sepia", dip=(k == 0)))
    out.append(line([(top[0], top[1] - 0.2), (top[0] + 0.6, top[1] - 1.8)], 0.14, 0.08, dip=False))
    return out


def blossom(c, kind="full", tone="mid", rot=0.0, size=1.0):
    """梅花：五瓣（側面三瓣）按—提圓點；墨色細蕊。花苞一點濃紅 + 墨蒂。"""
    out, ink = [], []
    if kind == "bud":
        out.append(make([c, (c[0] + 0.3, c[1] - 0.5)], lambda t: 0.4 * size, "scarlet", tone="dense", dip=False))
        ink.append(dot((c[0] - 0.1, c[1] + 1.2 * size), 0.18, dip=False))
        return out, ink
    angs = [rot + k * 72 for k in range(5)] if kind == "full" else [rot - 50, rot - 90, rot - 130]
    for i, a in enumerate(angs):
        out.append(make([polar(c, a, 1.1 * size), polar(c, a + 25, 1.5 * size)], lambda t: 0.48 * size, "scarlet",
                        tone=tone, dip=(i == 0), soft=0.1))
    for i in range(5 if kind == "full" else 3):
        a = -90 + (i - 2) * 32
        tip = polar(c, a, 1.8 * size)
        ink.append(make([polar(c, a, 0.3), tip], prof_line(0.04, 0.02), "sepia", dip=False))
        ink.append(dot(tip, 0.07, dip=False))
    return out, ink


def plum_spray(base, limbs, flowers):
    """瓶插梅：枝按段寫（每段一筆、轉折處留縫），花沿枝點綴。"""
    ink, color = [], []
    for pts, p0, p1 in limbs:
        n = len(pts) - 1
        for k in range(n):
            a, b = pts[k], pts[k + 1]
            if k:
                d = np.subtract(b, a); d = d / (np.linalg.norm(d) + 1e-9)
                a = tuple(np.add(a, d * 0.4))
            pa, pb = p0 + (p1 - p0) * k / n, p0 + (p1 - p0) * (k + 1) / n
            ink.append(make([a, b], prof_line(pa, pb), "sepia", dip=(k == 0), reach=60, load=0.95))
    for c, kind, tone, rot in flowers:
        o, i = blossom(c, kind, tone, rot)
        color += o; ink += i
    return color, ink


# ================================================================ 1. 山水立軸
@legacy
def shanshui_lake():
    """湖 · 靜坐：遠山兩層（淡紫群青、淡天藍青），湖面留白幾道水紋，左下近岸一棵松，松下一人背坐看山。"""
    first = []
    c = (60.0, 22.0)
    first += [make([polar(c, a, 3.2) for a in range(0, 361, 20)], lambda t: 0.6, "scarlet", tone="pale", soft=0.6),
              make([(c[0] - 2.5, c[1] + 1), (c[0] + 2.5, c[1] + 1)], lambda t: 0.6, "lemon", tone="pale", soft=0.8)]
    S = []
    S += mountain(ridge([(5, 50), (14, 42), (22, 36), (30, 41), (40, 33), (50, 39), (60, 44), (70, 40), (76, 45)]),
                  60, "violet", "faint", "faint", 5.0)
    S += mountain(ridge([(5, 58), (12, 54), (20, 50), (29, 53), (38, 57), (48, 52), (56, 48), (65, 54), (76, 57)]),
                  66, "sky", "faint", "pale", 3.0, dots=4)
    for y, x0, x1, tone in [(70, 12, 40, "pale"), (76, 34, 66, "faint"), (83, 8, 30, "faint"), (90, 40, 72, "faint"),
                            (98, 20, 52, "faint")]:
        S.append(make([(x0, y), ((x0 + x1) / 2, y - 0.3), (x1, y)], prof_leaf(0.18, 0.5, 0.03, 0.8), "sky",
                      tone=tone, dip=True))
    S += place(E.cr_flock(), (22, 74), (54, 76), 0.5)
    bank = [(4, 120), (14, 117), (26, 118.5), (38, 122), (50, 128), (60, 134), (68, 140), (76, 143), (76, 152),
            (4, 152)]
    S += fill_poly(bank, 0, 2.6, 0.55, "sepia", "faint", 0.8)
    S += fill_poly([(4, 120), (14, 117), (26, 118.5), (38, 122), (50, 128), (38, 125), (22, 122), (4, 124)], 0, 1.6,
                   0.4, "bronze", "pale", 0.6)
    S.append(make([(4, 120), (14, 117), (26, 118.5), (38, 122), (50, 128), (60, 134), (68, 140), (76, 143)],
                  prof_line(0.26, 0.1), "sepia", dip=True, reach=40, load=0.9))
    for x in (12, 20, 31, 44, 56):
        S.append(make([(x, 121 + (x - 12) * 0.25), (x - 1.5, 127 + (x - 12) * 0.25)], prof_leaf(0.2, 0.3, 0.1),
                      "sepia", tone="mid", dip=False, reach=10, load=0.55))
    with no_zones():
        pine = M.plant_pine(4)
    S += place(pine, (62, 157), (17, 152), 0.72, mirror=True)
    S += figure_seated((33, 121.0), 1.8, robe="sepia")
    return order(S, first)


@legacy
def shanshui_ferry():
    """渡口 · 細雨行舟：雲中遠山（下半被霧吃掉），細雨；江心一葉小舟、斗笠船家；右下蘆葦岸，岸上一人撐紅傘。"""
    S, first = [], []
    for k in range(16):
        rng = np.random.default_rng(k)
        x, y = 14 + k * 3.6 + rng.uniform(-1, 1), 16 + rng.uniform(0, 14)
        first.append(line([(x, y), polar((x, y), 106, rng.uniform(5, 9))], 0.06, 0.01, "sky", "faint", dip=(k % 6 == 0)))
    S += mountain(ridge([(5, 44), (12, 36), (19, 30), (25, 35), (31, 28), (38, 37), (45, 42)], 30), 52, "sepia",
                  "faint", "faint", 5.0, dots=0)
    S += mountain(ridge([(38, 48), (46, 41), (54, 37), (62, 43), (70, 39), (76, 44)], 30), 56, "violet", "faint",
                  "pale", 4.0)
    for y, x0, x1 in [(58, 6, 34), (61, 40, 74)]:                         # 霧：只留山腳淡淡一抹
        S.append(make([(x0, y), (x1, y)], prof_leaf(0.4, 0.5, 0.05, 0.6), "sky", tone="faint", soft=1.0))
    boat = [st for st in M.g_boat() if tuple(st.pts[0]) != (33.5, 131.0)]
    S += place(boat, (22, 136), (34, 96), 0.8)
    S += figure_boatman((45.5, 94.5), 1.2)
    for y, x0, x1, tone in [(102, 16, 46, "pale"), (106, 26, 60, "faint"), (110, 10, 34, "faint")]:
        S.append(make([(x0, y), ((x0 + x1) / 2, y - 0.3), (x1, y)], prof_leaf(0.16, 0.5, 0.03, 0.8), "sky",
                      tone=tone, dip=True))
    bank = [(30, 152), (40, 136), (52, 129), (64, 126), (76, 125), (76, 152)]
    S += fill_poly(bank, 0, 2.6, 0.55, "sepia", "faint", 0.8)
    S.append(make([(30, 152), (40, 136), (52, 129), (64, 126), (76, 125)], prof_line(0.24, 0.1), "sepia", dip=True,
                  reach=40, load=0.9))
    with no_zones():
        reed = E.plant_reed(3)
    S += place(reed, (52, 156), (64, 150), 0.62)
    S += figure_umbrella((52, 128.5), 1.5)
    return order(S, first)


# ================================================================ 2. 清供
@legacy
def qinggong_plum():
    """清供 · 梅瓶柿子：青瓷梅瓶插一枝紅梅；案上兩顆柿子（事事如意）、一片落瓣。"""
    S = []
    table_y = 128.0
    v, L, R = vessel(MEIPING, 33, 81, 1.0, "sky", "pale")
    S += v
    S += fill_poly([(4.5, table_y + 0.5), (75.5, table_y + 0.5), (75.5, table_y + 4), (4.5, table_y + 4)], 0, 2.0,
                   0.4, "sepia", "faint", 0.9)
    S.append(line([(4.5, table_y), (75.5, table_y)], 0.12, 0.1, "sepia", "mid"))
    mouth = (33, 81)
    limbs = [
        ([mouth, (29, 69), (31, 57), (24, 44), (21, 33)], 0.36, 0.1),
        ([(33.5, 81), (40, 72), (49, 66), (57, 58), (63, 52)], 0.3, 0.08),
        ([(31, 57), (38, 49), (40, 39)], 0.18, 0.06),
        ([(49, 66), (53, 73), (58, 76)], 0.16, 0.05),
        ([(24, 44), (17, 40)], 0.12, 0.04),
    ]
    flowers = [((21, 31), "bud", "dense", 0), ((25, 39), "full", "mid", 10), ((19, 45), "side", "mid", 0),
               ((29, 52), "full", "dense", 30), ((35, 47), "side", "pale", 20), ((40, 37), "bud", "dense", 0),
               ((44, 63), "full", "mid", 50), ((53, 59), "full", "pale", 5), ((61, 50), "full", "mid", 70),
               ((64, 54), "bud", "dense", 0), ((57, 74), "side", "mid", -10), ((33, 64), "bud", "dense", 0)]
    col, ink = plum_spray(mouth, limbs, flowers)
    S += col + ink
    S += persimmon((61, 120.5), 5.6, back=True)
    S += persimmon((53, 122.5), 5.2)
    S.append(dab((15, 126.5), 15, 2.6, 0.45, "scarlet", "mid"))
    return order(S)


@legacy
def qinggong_chrys():
    """清供 · 陶罐秋菊：陶罐裡兩朵黃菊；案頭一壺一盞、熱氣裊裊。"""
    S = []
    table_y = 132.0
    v, L, R = vessel(POT, 27, 105, 1.0, "sepia", "faint", outline="dense")
    S += v
    for yy in (113, 116.5):
        S.append(make(ellipse((27, yy), 10.6 if yy < 115 else 10.9, 1.2, 10, 170, 0, 12), prof_line(0.06, 0.06),
                      "sepia", tone="mid", dip=False))
    S += fill_poly([(4.5, table_y + 0.5), (75.5, table_y + 0.5), (75.5, table_y + 4), (4.5, table_y + 4)], 0, 2.0,
                   0.4, "sepia", "faint", 0.9)
    S.append(line([(4.5, table_y), (75.5, table_y)], 0.12, 0.1, "sepia", "mid"))
    with no_zones():
        ch = M.plant_chrys(1)
    S += place(ch, (57, 156), (27, 106), 0.62)
    tea = M.g_teaset()
    tea = [s for s in tea if not (s.tone == "pale" and len(s.pts) <= 12 and min(p[1] for p in s.pts) > 145)]
    S += place(tea, (22, 145.5), (58, table_y), 0.8)
    S.append(dab((44, 130.5), -20, 2.6, 0.35, "lemon", "dense"))
    S.append(dab((47.5, 131), 30, 2.2, 0.32, "lemon", "mid"))
    return order(S)


# ================================================================ 3. 窗景
@legacy
def window_round():
    """窗景 · 圓窗竹月：粉牆圓窗，窗外一彎月、幾竿風竹（被窗框裁切）；窗下一盞茶，窗邊兩隻燕子。"""
    c, r = (40.0, 62.0), 25.0
    inner = lambda p: math.dist(p, c) < r - 2.2
    S, first = [], []
    first += clip(place(E.sky_moon(), E.SKY_C, (29, 50), 0.75), inner)
    H.rng = np.random.default_rng(5)
    H.WIND = 25
    inside = []
    sb, at2 = H.stalk((31, 92), (31, 80), (33, 66), (35, 44), [0, .25, .5, .75, 1], 0.26, 0.18, tone="mid")
    inside += sb
    for t, ang, L in [(1.0, -45, 7), (.75, -25, 9), (.5, -15, 8)]:
        br, lv = H.wind_branch(tuple(at2(t)), ang, L, tone="pale", size=0.75, back=True)
        inside += br + lv
    sa, at = H.stalk((49, 92), (50, 76), (47, 58), (45, 38), [0, .18, .36, .52, .67, .8, .91, 1], 0.42, 0.24)
    inside += sa
    for t, ang, L in [(.91, -45, 8), (.8, -30, 11), (.67, -18, 12), (.52, -10, 10), (.36, 0, 9)]:
        br, lv = H.wind_branch(tuple(at(t)), ang, L, size=0.78, leaves=(0.5, 0.8, 1.0), n_leaf=(2, 2, 3))
        inside += br + lv
    S += clip(inside, inner)
    S.append(make(ellipse(c, r, r, 0, 360, 0, 72), prof_line(0.34, 0.34), "sepia", tone="mid", dip=True, reach=400))
    S.append(make(ellipse(c, r - 2.0, r - 2.0, 0, 360, 0, 72), prof_line(0.08, 0.08), "sepia", tone="mid",
                  dip=False, reach=400))
    S.append(make(ellipse(c, r + 2.2, r + 2.2, 0, 360, 0, 72), prof_line(0.06, 0.06), "sepia", tone="pale",
                  dip=False, reach=400))
    S += fill_poly([(6, 108), (74, 108), (74, 111.5), (6, 111.5)], 0, 1.6, 0.35, "sepia", "pale", 0.6)
    S.append(line([(6, 107.5), (74, 107.5)], 0.14, 0.12))
    tea = [s for s in M.g_teaset() if not (s.tone == "pale" and min(p[1] for p in s.pts) > 145)]
    S += place(tea, (22, 145.5), (30, 107.5), 0.75)
    S += place(E.cr_swallows(), (20, 73), (64, 124), 0.85)
    return order(S, first)


@legacy
def window_fan():
    """窗景 · 扇窗紅梅：扇形花窗，窗內淡紫暮色、一枝紅梅橫斜而過；窗外左上掛一盞紅燈籠，右下一盆蘭。"""
    c, r0, r1, a0, a1 = (40.0, 108.0), 24.0, 64.0, 230.0, 310.0
    def inner(p, m=1.8):
        d = math.dist(p, c)
        a = math.degrees(math.atan2(p[1] - c[1], p[0] - c[0])) % 360
        return r0 + m < d < r1 - m and a0 + 2.0 < a < a1 - 2.0
    outer_arc = [polar(c, a, r1) for a in np.linspace(a0, a1, 40)]
    inner_arc = [polar(c, a, r0) for a in np.linspace(a1, a0, 20)]
    S, first = [], []
    first += clip(fill_poly(outer_arc + inner_arc, 0, 2.6, 0.55, "violet", "faint", 1.0), lambda p: inner(p, 2.5))
    first += clip(fill_poly(ellipse((53, 58), 3.6, 3.6, 0, 360, 0, 20), 0, 1.4, 0.3, "lemon", "pale", 0.5,
                            inset=0.2), inner)
    limbs = [
        ([(14, 82), (24, 72), (33, 68), (44, 60), (55, 54), (66, 46)], 0.42, 0.1),
        ([(33, 68), (36, 58), (34, 48)], 0.2, 0.06),
        ([(44, 60), (50, 64), (57, 66)], 0.16, 0.05),
        ([(55, 54), (58, 46)], 0.12, 0.04),
    ]
    flowers = [((24, 70), "full", "mid", 10), ((30, 64), "side", "pale", 0), ((36, 57), "full", "dense", 30),
               ((34, 47), "bud", "dense", 0), ((42, 57), "bud", "dense", 0), ((48, 62), "full", "mid", 40),
               ((57, 64), "side", "mid", 0), ((54, 50), "full", "pale", 15), ((58, 45), "bud", "dense", 0),
               ((63, 48), "full", "mid", 60), ((40, 64), "side", "mid", -20)]
    col, ink = plum_spray((14, 82), limbs, flowers)
    S += clip(col + ink, inner)
    frame = outer_arc + inner_arc + [outer_arc[0]]
    S.append(make(frame, prof_line(0.3, 0.3), "sepia", tone="mid", dip=True, reach=400))
    S.append(make([polar(c, a, r1 + 2.0) for a in np.linspace(a0 - 1.5, a1 + 1.5, 40)], prof_line(0.06, 0.06),
                  "sepia", tone="pale", dip=False, reach=400))
    S.append(make([polar(c, a, r0 - 2.0) for a in np.linspace(a0 - 3, a1 + 3, 20)], prof_line(0.06, 0.06), "sepia",
                  tone="pale", dip=False, reach=400))
    lan = [s for s in M.g_lantern() if not (s.paint == "sepia" and s.press and s.press[0] >= 0.19 and
                                            s.pts[0][0] < 12)]
    lan = place(lan, (31.5, 118.6), (13, 22), 0.75)
    S += lan
    pot, L, R = vessel([(5.5, 0), (5.8, 1), (5.2, 6), (4.2, 10)], 60, 133, 1.0, "sky", "pale")
    S += pot
    with no_zones():
        orc = E.plant_orchid(2)
    S += place(orc, (54, 150), (60, 133.5), 0.42)
    S.append(line([(40, 143.5), (76, 143.5)], 0.1, 0.03, "sepia", "pale"))
    return order(S, first)


if __name__ == "__main__":
    groups = {
        "山水": [("湖 · 靜坐看山", shanshui_lake, ("安", 66, 140)), ("渡口 · 細雨行舟", shanshui_ferry, ("遠", 8, 140))],
        "清供": [("梅瓶 · 事事如意", qinggong_plum, ("暖", 66, 14)), ("陶罐秋菊 · 一壺茶", qinggong_chrys, ("安", 66, 14))],
        "窗景": [("圓窗 · 竹月", window_round, ("遠", 8, 140)), ("扇窗 · 紅梅燈籠", window_fan, ("暖", 8, 140))],
    }
    for g, items in groups.items():
        imgs = []
        for k, (label, fn, (ch, sx, sy)) in enumerate(items):
            seq = fn()
            cv = paint_all(seq, seal=(sx, sy, 5.5, ch), seed=k + 3)
            imgs.append(to_img(cv, 0.5, f"{label}（{len(seq)}筆）"))
            print(g, label, len(seq), "筆")
        sheet(imgs, 2, OUT / f"style_{g}.png")
