"""新增素材：天色 4 種、植物 5 種、小生靈 3 種、地景/器物 9 種。

設計座標同 elements.py：天色中心 (22,27)；小生靈 x 7–36, y 48–90；地景 x 6–40, y 104–148；植物在右側。
天色 / 小生靈 / 地景由 catalog 等比放進畫幅；植物骨架用 L.P()、細部長度用 L.D()（見 layout.py）。
"""
import math

import numpy as np

import hero as H
import layout as LY
from elements import SKY_C, jit, rng_set, tagged, keep_out, spread
from painter import make, cubic, quad, polar, prof_leaf, prof_line


# ================================================================ 通用工具
def line(pts, p0, p1, paint="sepia", tone="dense", tail=0.0, **kw):
    return make(pts, prof_line(p0, p1, tail), paint, tone=tone, **kw)


def dab(c, ang, L, p, paint, tone="dense", soft=0.0, at=0.4, **kw):
    a = polar(c, ang, -L / 2)
    b = polar(c, ang, L / 2)
    return make([a, b], prof_leaf(p, at, 0.15, 0.9), paint, tone=tone, soft=soft, **kw)


def dot(c, p, paint="sepia", tone="dense", **kw):
    return make([c, (c[0] + 0.15, c[1] + 0.15)], lambda t: p, paint, tone=tone, **kw)


def ellipse(c, rx, ry, a0=0, a1=360, rot=0.0, n=None):
    n = n or max(8, int(abs(a1 - a0) / 6))
    out = []
    cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    for a in np.linspace(a0, a1, n):
        x, y = rx * math.cos(math.radians(a)), ry * math.sin(math.radians(a))
        out.append((c[0] + x * cr - y * sr, c[1] + x * sr + y * cr))
    return out


def fill_poly(poly, angle=0.0, spacing=2.4, p=0.6, paint="sepia", tone="pale", soft=0.2, inset=0.6, rows_per_dip=5):
    """水彩平塗：蛇形往返的連續筆（機器人一筆不抬），每 rows_per_dip 行回碟蘸一次色。"""
    soft = max(soft, 0.5)
    p = max(p, (spacing * 1.5 - 0.35) / 4.4)
    a = math.radians(angle)
    ca, sa = math.cos(-a), math.sin(-a)
    rot = [(x * ca - y * sa, x * sa + y * ca) for x, y in poly]
    ys = [q[1] for q in rot]
    rows = []
    y = min(ys) + spacing * 0.5
    while y < max(ys):
        xs = []
        for (x0, y0), (x1, y1) in zip(rot, rot[1:] + rot[:1]):
            if (y0 <= y < y1) or (y1 <= y < y0):
                xs.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
        xs.sort()
        if len(xs) >= 2 and xs[-1] - xs[0] - 2 * inset > 0.4:
            rows.append((xs[0] + inset, xs[-1] - inset, y))
        y += spacing
    back = lambda q: (q[0] * math.cos(a) - q[1] * math.sin(a), q[0] * math.sin(a) + q[1] * math.cos(a))
    out = []
    for c0 in range(0, len(rows), rows_per_dip):
        path = []
        for k, (xa, xb, yy) in enumerate(rows[c0:c0 + rows_per_dip]):
            path += [(xa, yy), (xb, yy)] if (c0 + k) % 2 == 0 else [(xb, yy), (xa, yy)]
        path = [back(q) for q in path]
        if len(path) >= 2:
            out.append(make(path, lambda t: p, paint, tone=tone, soft=soft, dip=True, reach=400))
    return out


# ================================================================ 天色（新增）
def sky_crescent():
    """新月：一筆變寬的檸檬黃月牙 + 外側極淡紫群青烘染。"""
    c, r = SKY_C, 7.5
    out = []
    for k, a0 in enumerate((110, 250)):
        arc = [polar(c, a, r + 3.5) for a in range(a0, a0 + 130, 8)]
        out.append(make(arc, prof_leaf(0.9, 0.5, 0.2, 0.7), "violet", tone="faint", soft=1.1, dip=(k == 0)))
    c2, r2 = (c[0] + 3.4, c[1] - 1.5), r - 0.5
    pts = []
    for a in range(60, 301, 5):
        u = (math.cos(math.radians(a)), math.sin(math.radians(a)))
        bx, by = c[0] - c2[0], c[1] - c2[1]
        b = bx * u[0] + by * u[1]
        disc = b * b - (bx * bx + by * by - r2 * r2)
        s = -b + math.sqrt(disc) if disc > 0 else 0
        th = r - s
        if th > 0.3:
            m = (r + s) / 2
            pts.append((c[0] + m * u[0], c[1] + m * u[1], th))
    from painter import Stroke
    w2p = lambda w: max(0.02, (w - 0.35) / 4.4)
    out.append(Stroke([(round(x, 2), round(y, 2)) for x, y, _ in pts], [round(w2p(w), 3) for *_, w in pts],
                      "lemon", tone="mid", dip=True))
    return tagged(out, "sky")


def sky_stars():
    """星斗：北斗七星。每顆 = 極淡檸檬黃柔光 + 濃檸檬黃星核；另有幾點淡天藍青小星。"""
    c = SKY_C
    stars = [(-13, -7), (-8.5, -5.5), (-4, -3.2), (0, -1.8), (1.2, 4.6), (9.2, 5.6), (9.8, -0.4)]
    out = []
    for k, (dx, dy) in enumerate(stars):
        p = (c[0] + dx, c[1] + dy)
        out.append(dab(p, 0, 3.4, 0.95, "lemon", tone="pale", soft=1.3, dip=(k == 0)))
    for dx, dy in stars:
        out.append(dot((c[0] + dx, c[1] + dy), 0.34, "lemon", "dense"))
    for dx, dy in [(-12, 6), (-4, 9), (5, -9), (13, -6), (-9, -12)]:
        out.append(dot((c[0] + dx, c[1] + dy), 0.1, "sky", "mid"))
    for dx, dy in [(0, -1.8), (9.2, 5.6)]:                       # 兩顆亮星的十字星芒
        p = (c[0] + dx, c[1] + dy)
        out += [line([polar(p, 90, 1.8), polar(p, 270, 1.8)], 0.05, 0.02, "lemon", "mid", dip=False),
                line([polar(p, 0, 1.8), polar(p, 180, 1.8)], 0.05, 0.02, "lemon", "mid", dip=False)]
    return tagged(out, "sky")


def sky_rain():
    """細雨：頂部一抹淡紫灰的雲 + 斜斜的天藍青細雨絲。"""
    c = SKY_C
    out = [make(quad((c[0] - 14, c[1] - 9), (c[0], c[1] - 12), (c[0] + 14, c[1] - 9.5)), prof_leaf(0.9, 0.5, 0.2, 0.6),
                "violet", tone="faint", soft=1.0),
           make(quad((c[0] - 9, c[1] - 6.5), (c[0] + 2, c[1] - 8), (c[0] + 11, c[1] - 6)), prof_leaf(0.7, 0.5, 0.2, 0.6),
                "sepia", tone="faint", soft=1.0)]
    rng = np.random.default_rng(5)
    for k in range(18):
        x = c[0] - 13 + k * 1.55 + rng.uniform(-0.6, 0.6)
        y = c[1] - 4 + rng.uniform(-1.5, 9)
        L = rng.uniform(4.5, 8.5)
        out.append(line([(x, y), polar((x, y), 106, L)], 0.1, 0.02, "sky", "pale" if k % 3 else "mid",
                        dip=(k % 6 == 0)))
    return tagged(out, "sky")


def sky_rainbow():
    """虹：三道同心弧（淡猩紅 / 檸檬黃 / 淡天藍青），兩端淡出。"""
    c = (SKY_C[0] + 2, SKY_C[1] + 16)
    out = []
    for r, paint, tone in [(17.0, "scarlet", "pale"), (14.6, "lemon", "mid"), (12.2, "sky", "pale")]:
        arc = [polar(c, a, r) for a in range(198, 343, 5)]
        out.append(make(arc, prof_leaf(0.55, 0.5, 0.05, 0.8), paint, tone=tone, soft=0.6, dip=True))
    return tagged(out, "sky")


# ================================================================ 植物（新增）
def plant_willow(seed):
    """柳：右上角伸入一根老枝，垂下七條長長的柳絲，絲上細長柳葉斜斜向下，被風吹向右。"""
    rng_set(seed)
    lay, opt = LY.get().plant("柳")
    P, D = lay.P, lay.D
    out, leaves = [], []
    br1 = cubic((76, 9), (68, 12 + jit(1)), (58, 13 + jit(2)), (46 + jit(2), 21 + jit(2)), 30)    # 設計座標
    br2 = cubic(br1[12], (64, 22), (62, 30), (60 + jit(2), 38), 20)
    anchors = [br1[i] for i in (6, 14, 21, 27)] + [br2[i] for i in (7, 13, 19)]
    br1, br2 = [P(p) for p in br1], [P(p) for p in br2]
    out.append(make(br1, prof_line(0.5, 0.14), "sepia", dip=True, reach=60, load=0.9))
    out.append(make(br2, prof_line(0.24, 0.08), "sepia", dip=False))
    for k, s in enumerate(anchors):
        Ls = 75 + jit(25) + (25 if k in (1, 4) else 0)
        sway = (7 + jit(4)) * opt.get("sway", 1.0)
        strand = cubic(s, (s[0] - 1.5, s[1] + Ls * 0.3), (s[0] + sway * 0.8, s[1] + Ls * 0.65),
                       (s[0] + sway, s[1] + Ls), 50)
        strand = [P(p) for p in strand]
        strand = [p for p in strand if p[1] < lay.bottom - 6 and p[0] < lay.right + 0.5]
        if len(strand) < 5 or k in opt.get("skip", ()):
            continue
        out.append(make(strand, prof_line(0.09, 0.03), "bronze", tone="mid", dip=(k % 3 == 0), reach=250))
        n = len(strand)
        for i in range(4, n - 1, 2):
            p, q = strand[i], strand[i + 1]
            ang = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
            side = 1 if (i // 2) % 2 else -1
            la = ang - side * 22 + jit(5)
            Ln = D((5.0 - 1.5 * i / n) * (0.8 + jit(0.2)))
            leaves.append(make([p, polar(p, la + side * 5, Ln * 0.5), polar(p, la, Ln)],
                               prof_leaf(0.3, 0.3, 0.06, 1.3), "bronze", tone="dense" if (i + k) % 4 else "mid",
                               dip=(len(leaves) % 10 == 0)))
    return keep_out(tagged(out + leaves, "plant"), grounded=False)        # 垂掛，不從地上長


def plant_pine(seed):
    """松：右下老幹斜上，乾筆勾皴；三四根橫枝；松針成扇形一簇一簇（墨線），底下襯一層淡青銅綠。"""
    rng_set(seed)
    lay = LY.get()
    P, D = lay.P, lay.D
    ink, color = [], []
    L = cubic(P((62, 157)), P((64, 128)), P((54, 108)), P((58 + jit(2), 70)), 30)    # 這個函式裡 L 是樹幹左緣
    R = [(x + D(5.5 - 2.5 * i / 29), y + D(0.5)) for i, (x, y) in enumerate(L)]
    top = cubic(L[-1], P((60, 58)), P((55, 50)), P((52 + jit(2), 42)), 12)
    color += fill_poly(L + R[::-1], angle=80, spacing=2.2, p=0.55, paint="sepia", tone="mid", soft=0.3)
    ink.append(make(L, prof_line(0.32, 0.2), "sepia", dip=True, reach=50, load=0.9))
    ink.append(make(R, prof_line(0.26, 0.14), "sepia", tone="mid", dip=True, reach=40, load=0.8))
    ink.append(make(top, prof_line(0.22, 0.08), "sepia", dip=False))
    for i in range(4, 28, 3):                                     # 鱗皴：小弧
        c = ((L[i][0] + R[i][0]) / 2 + jit(0.8), (L[i][1] + R[i][1]) / 2 + jit(0.8))
        ink.append(make([polar(c, 200, D(1.3)), polar(c, 270, D(0.6)), polar(c, 340, D(1.3))], prof_line(0.08, 0.05), "sepia",
                        tone="mid", dip=False))
    branches = [  # (起點, 經過, 終點)
        (L[19], (47, 88), P((40 + jit(2), 86))),
        (R[14], (66, 100), P((69, 95))),
        (L[27], (64, 62), P((68, 57))),
        (top[8], (46, 44), P((42, 40))),
    ]
    tufts = []
    for a, m, b in branches:
        pts = quad(a, P((m[0] + jit(1.5), m[1] + jit(1.5))), b, 16)
        ink.append(make(pts, prof_line(0.28, 0.08), "sepia", dip=False))
        tufts += [b, pts[9]]
    tufts.append(top[-1])
    for c in tufts:                                               # 松針簇
        c = (c[0] + D(jit(1)), c[1] + D(-1.5 + jit(1)))
        color.append(make([polar(c, 195, D(6.5)), polar(c, 270, D(5.5)), polar(c, 345, D(6.5))], lambda t: 0.95,
                          "bronze", tone="mid", soft=0.6, dip=True))
        for k in range(13):
            a = -170 + k * 13 + jit(4)
            ink.append(line([c, polar(c, a, D(7.0 + jit(0.8)))], 0.1, 0.02, "sepia", dip=(k == 0)))
    if lay.flat:            # 單一濃度：樹幹不用淡墨平塗（原液會成一整塊黑），改沿樹幹中線一筆粗乾筆（飛白出樹皮）；松針底的綠改細一點
        color = [st for st in color if st.paint != "sepia"]
        for st in color:
            st.press = [round(w * 0.5, 3) for w in st.press]
        mid = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(L, R)] + top[1:6]
        n = len(mid)
        for k, (i0, i1) in enumerate([(0, n // 3 + 1), (n // 3, 2 * n // 3 + 1), (2 * n // 3, n)]):   # 分三段，每段重新蘸墨
            p0, p1 = 0.62 - 0.1 * k, 0.52 - 0.12 * k
            ink.insert(k, make(mid[i0:i1], prof_line(p0, p1), "sepia", dip=True, reach=55, load=0.95, solid=True))
        for st in ink:
            if st.reach in (50, 40):                       # 樹幹兩側輪廓：墨夠畫完全長
                st.reach = 140
    return keep_out(tagged(color + ink, "plant"))


def plant_lotus(seed):
    """荷：一張大荷葉（青銅綠放射狀濕筆 + 墨線葉脈）、一朵淡粉荷花、一個花苞。"""
    rng_set(seed)
    lay, _ = LY.get().plant("荷")
    P, D = lay.P, lay.D
    color, ink = [], []
    lcd = (60 + jit(2), 106 + jit(2))                             # 設計座標
    lc = P(lcd)
    rx, ry, rot = D(17.0), D(8.5), -8 + jit(4)
    rim = ellipse(lc, rx, ry, 0, 360, rot, 25)
    color += fill_poly(rim, angle=rot, spacing=2.6, p=0.6, paint="bronze", tone="mid", soft=0.5)
    for k, p in enumerate(rim[1:-1:3]):                           # 幾筆濃色放射，帶出葉面起伏
        color.append(make([lc, (lc[0] + (p[0] - lc[0]) * 0.9, lc[1] + (p[1] - lc[1]) * 0.9)],
                          prof_leaf(0.45, 0.6, 0.1, 0.8), "bronze", tone="faint", soft=0.8, dip=(k == 0)))
    for k, p in enumerate(rim[1:-1:3]):                           # 葉脈（細）
        ink.append(line([lc, (lc[0] + (p[0] - lc[0]) * 0.75, lc[1] + (p[1] - lc[1]) * 0.75)], 0.03, 0.01, "bronze", "dense",
                        dip=(k == 0)))
    stem1 = quad(P((lcd[0] + 1, lcd[1] + 3)), P((lcd[0] + 3, 135)), P((58, 157)), 20)
    fcd = (52 + jit(2), 58 + jit(2))
    stem2 = quad(P((fcd[0] + 1, fcd[1] + 8)), P((fcd[0] + 8, 110)), P((55, 157)), 30)
    budd = (69 + jit(1.5), 78 + jit(2))
    stem3 = quad(P((budd[0], budd[1] + 6)), P((budd[0] - 2, 120)), P((60, 157)), 24)
    fc, bud = P(fcd), P(budd)
    for st in (stem1, stem2, stem3):
        color.append(make(st, prof_line(0.26, 0.2), "bronze", tone="dense", dip=True, reach=200))
        for i in range(3, len(st) - 2, 4):                        # 莖上刺點
            ink.append(dot((st[i][0] + 0.7 * (1 if i % 8 else -1), st[i][1]), 0.08, "sepia", "mid", dip=False))
    base = P((fcd[0], fcd[1] + 8))
    for k, (a, L, tone) in enumerate([(-122, 14, "pale"), (-58, 14, "pale"), (-90, 15.5, "pale"),
                                      (-145, 11, "pale"), (-35, 11, "pale")]):
        L = D(L)
        tip = polar(base, a + jit(4), L)
        mid = polar(base, a + jit(4), L * 0.5)
        color.append(make([base, mid, tip], prof_leaf(1.0, 0.55, 0.35, 0.55), "scarlet", tone=tone, soft=0.2,
                          dip=(k == 0)))
        color.append(dab(polar(base, a, L * 0.84), a, D(4.0), 0.6, "scarlet", tone="mid", soft=0.3))
    color.append(dab((base[0], base[1] - D(4.5)), 0, D(3.6), 0.55, "lemon", tone="mid"))
    color.append(make([(bud[0], bud[1] + D(5)), (bud[0] - D(0.5), bud[1] - D(4))], prof_leaf(0.8, 0.45, 0.25, 0.9),
                      "scarlet", tone="pale", soft=0.2, dip=True))
    color.append(dab((bud[0] - D(0.4), bud[1] - D(2.5)), -95, D(3.5), 0.45, "scarlet", tone="mid", soft=0.3))
    if lay.flat:            # 單一濃度：葉面極淡的放射筆不畫；葉脈改用墨（同色畫在綠葉上看不見）
        color = [st for st in color if not (st.paint == "bronze" and st.tone == "faint")]
        for st in ink:
            if st.paint == "bronze":
                st.paint = "sepia"
    return keep_out(tagged(color + ink, "plant"))


def plant_wisteria(seed):
    """紫藤：右上一根扭轉的老藤，垂下五串花穗。花穗上濃下淡、上寬下窄，每朵一點紫群青。"""
    rng_set(seed)
    lay, opt = LY.get().plant("紫藤")
    P, D = lay.P, lay.D
    ink, color = [], []
    vine = cubic(P((78, 12)), P((66, 6 + jit(2))), P((58, 24 + jit(2))), P((44 + jit(2), 18 + jit(2))), 36)
    vine2 = cubic(vine[10], P((68, 28)), P((72, 36)), P((66, 46)), 16)
    ink.append(make(vine, prof_line(0.5, 0.15), "sepia", dip=True, reach=50, load=0.9))
    ink.append(make(vine2, prof_line(0.28, 0.08), "sepia", dip=False))
    ink.append(make(cubic(vine2[-1], P((65, 54)), P((68, 60)), P((67, 66)), 10), prof_line(0.12, 0.04), "sepia",
                    tone="mid", dip=False))                       # 一段垂下的細藤，掛住最長的那串
    racemes = [(vine[30], 38), (vine[22], 50), (vine[16], 44), (vine2[10], 34), (vine[6], 30),
               (P((67, 66)), 64), (vine[19], 72)]                 # 後兩串是長穗，一直垂到畫面中下部
    for r, (top, L) in enumerate(racemes):
        L += jit(5)
        sway = D(3 + jit(2))
        if r in opt.get("skip", ()):
            continue
        axis = cubic(top, (top[0] + 0.5, top[1] + L * 0.4), (top[0] + sway, top[1] + L * 0.75),
                     (top[0] + sway * 1.3, top[1] + L), 30)
        n = max(18, int(L / 2.4))
        for i in range(n):
            f = i / (n - 1)
            p = axis[int(f * 29)]
            wid = D(3.4 * (1 - 0.7 * f))
            off = wid * (0.5 if i % 2 else -0.5) + D(jit(0.4))
            c = (p[0] + off, p[1])
            tone = "dense" if f < 0.35 else ("mid" if f < 0.7 else "pale")
            color.append(dab(c, 90 + (25 if i % 2 else -25), D(2.2 * (1 - 0.4 * f)),
                             0.5 * (1 - 0.45 * f) * opt.get("dot", 1.0), "violet",
                             tone=tone, dip=(i % 6 == 0)))
        ink.append(line(axis[:8], 0.06, 0.03, "sepia", "mid", dip=False))
    for k, base in enumerate([vine[26], vine[12], vine2[6]]):     # 羽狀複葉
        ang = 60 + jit(20) if k != 1 else 120 + jit(10)
        rach = [base, polar(base, ang, D(6)), polar(base, ang + 8, D(12))]
        color.append(line(rach, 0.08, 0.04, "bronze", "mid", dip=True))
        for i in range(1, 6):
            pt = quad(*rach, 6)[i]
            for side in (1, -1):
                color.append(dab(polar(pt, ang + side * 55, D(2.4)), ang + side * 55, D(4.2), 0.4, "bronze",
                                 tone="mid"))
    return keep_out(tagged(color + ink, "plant"), grounded=False)        # 垂掛，不從地上長


def plant_chrys(seed):
    """菊：兩朵大菊（外圈長瓣 + 內圈短瓣，向心微捲，前短後長顯透視）、一個花苞；
    青銅綠三裂葉帶墨筋，墨莖。"""
    rng_set(seed)
    lay, _ = LY.get().plant("菊")
    P, D = lay.P, lay.D
    color, ink = [], []
    flowers = [((55 + jit(2), 58 + jit(2)), 10.5), ((66 + jit(1.5), 90 + jit(2)), 8.0)]     # 設計座標
    bud = (46 + jit(1.5), 80 + jit(2))
    base = (57, 156)
    for j, (fc, r) in enumerate(flowers + [(bud, 3.0)]):
        st = [P(p) for p in cubic((fc[0], fc[1] + r * 0.45), (fc[0] + 1, fc[1] + 25), (base[0] - 2, base[1] - 30),
                                  base, 30)]
        ink.append(make(st, prof_line(0.22, 0.15), "sepia", tone="mid", dip=True, reach=200))
        for k, i in enumerate((9, 16, 23) if j < 2 else (14,)):     # 葉
            p = st[i]
            side = 1 if (k + j) % 2 else -1
            ang = (-25 if side > 0 else -155) + jit(10)
            for da, Lf in [(0, 9.0), (-38, 6.5), (38, 6.5)]:
                Lf = D(Lf)
                color.append(make([p, polar(p, ang + da, Lf * 0.6), polar(p, ang + da, Lf)],
                                  prof_leaf(0.85, 0.5, 0.2, 0.7), "bronze", tone="mid" if da else "dense", soft=0.25,
                                  dip=(da == 0)))
            ink.append(line([p, polar(p, ang, D(7.5))], 0.06, 0.02, "sepia", "mid", dip=False))
    flowers = [(P(fc), D(r)) for fc, r in flowers]
    bud = P(bud)
    for fc, r in flowers:
        for ring, (n, f, pk, tone) in enumerate([(24, 1.0, 0.36, "mid"), (18, 0.62, 0.34, "dense"),
                                                 (10, 0.35, 0.3, "dense")]):
            for k in range(n):
                a = k * 360 / n + ring * 9 + jit(5)
                front = math.sin(math.radians(a))
                L = r * f * (1.0 - 0.3 * max(0, front)) * (0.88 + jit(0.12))
                tip = (fc[0] + L * math.cos(math.radians(a)), fc[1] + L * 0.78 * math.sin(math.radians(a)))
                p0 = polar(fc, a, D(0.8 + ring * 0.0))
                mid = polar(((p0[0] + tip[0]) / 2, (p0[1] + tip[1]) / 2), a + 90, D(0.6 * (1 if k % 2 else -1)))
                color.append(make([p0, mid, tip], prof_leaf(pk, 0.6, 0.2, 0.9), "lemon", tone=tone,
                                  dip=(k % 10 == 0)))
        color.append(dab(fc, 0, D(2.2), 0.45, "scarlet", tone="pale", soft=0.4))
        for k in range(5):
            ink.append(dot(polar(fc, k * 72 + 20, D(0.9)), 0.08, "sepia", "mid", dip=False))
    color.append(make([(bud[0], bud[1] + D(2.5)), (bud[0], bud[1] - D(3))], prof_leaf(0.8, 0.5, 0.3, 0.8), "lemon",
                      tone="mid", dip=True))
    ink.append(make([(bud[0] - D(1.8), bud[1] + D(2.4)), (bud[0], bud[1] + D(1)), (bud[0] + D(1.8), bud[1] + D(2.4))],
                    prof_line(0.12, 0.05), "sepia", tone="mid", dip=False))
    return keep_out(tagged(color + ink, "plant"))


def _fish(head, heading, s=1.0, curl=12):
    d = heading
    body = [head]
    p = head
    for i in range(6):
        p = polar(p, d + 180, 1.9 * s)
        body.append(p)
        d += curl / 6
    tail = body[-1]
    tail_dir = d + 180
    out = [make(body, prof_leaf(0.75 * s, 0.28, 0.4, 1.0), "scarlet", tone="mid", dip=True),
           dab(polar(head, heading + 180, 1.4 * s), heading, 2.6 * s, 0.55 * s, "scarlet", tone="dense")]
    for side in (1, -1):
        tp = polar(tail, tail_dir + side * 28, 5.0 * s)
        out.append(make([tail, polar(tail, tail_dir + side * 14, 2.6 * s), tp], prof_leaf(0.6, 0.6, 0.3, 0.5),
                        "scarlet", tone="pale", soft=0.4))
        fin = polar(head, heading + 180, 3.2 * s)
        out.append(dab(polar(fin, heading + 180 + side * 60, 1.6 * s), heading + 180 + side * 50, 3.0 * s, 0.4,
                       "scarlet", tone="pale", soft=0.3))
    eye = polar(polar(head, heading + 180, 0.9 * s), heading + 90, 0.6 * s)
    ink = [dot(eye, 0.12, "sepia", "dense", dip=True),
           line(body[1:5], 0.04, 0.02, "sepia", "mid", dip=False)]
    return out, ink


def cr_fish():
    """游魚：兩尾小紅魚首尾相逐，旁邊幾道極淡的天藍青水紋。"""
    a, ia = _fish(spread((31.0, 59.0)), 22, 1.35, 26)
    b, ib = _fish(spread((13.0, 80.0)), 202, 1.2, 26)
    w1, w2 = spread((26, 88)), spread((15, 54))
    water = [make(quad((w1[0] - 6, w1[1]), (w1[0], w1[1] - 1.2), (w1[0] + 6, w1[1])), prof_leaf(0.15, 0.5, 0.05), "sky",
                  tone="pale", dip=True),
             make(quad((w2[0] - 6, w2[1]), (w2[0], w2[1] - 1.2), (w2[0] + 6, w2[1])), prof_leaf(0.15, 0.5, 0.05), "sky",
                  tone="pale")]
    return tagged(a + b + water + ia + ib, "creature")


def cr_crane():
    """鶴：側身向右上飛，雙翼上舉。白身白翼留紙（淡墨勾輪廓），翼後緣外半段一整塊濃墨飛羽，
    羽尖散開幾筆；墨頸，頭頂一點猩紅；長腿向後伸。"""
    O, R, S = (25.5, 76.0), -14.0, 1.0
    cr, sr = math.cos(math.radians(R)), math.sin(math.radians(R))
    T = lambda p: (O[0] + S * (p[0] * cr - p[1] * sr), O[1] + S * (p[0] * sr + p[1] * cr))
    TT = lambda pts: [T(p) for p in pts]
    out = [dot(T((12.7, -4.0)), 0.32, "scarlet", "dense", dip=True)]
    for tip, scale, tone in [((-11.0, -14.5), 0.8, "pale"), ((-6.0, -18.0), 1.0, "mid")]:   # 遠翼、近翼
        sh, root = (1.5, -1.6), (-3.2, -1.0)
        lead = quad(sh, (0.5 * (sh[0] + tip[0]) + 3.2, 0.5 * (sh[1] + tip[1]) - 1.2), tip, 16)
        trail = quad(root, (0.5 * (root[0] + tip[0]) + 1.2, 0.5 * (root[1] + tip[1]) + 2.0), tip, 16)
        out.append(make(TT(lead), prof_line(0.08, 0.03), "sepia", tone=tone, dip=False))
        out.append(make(TT(trail[:9]), prof_line(0.05, 0.04), "sepia", tone="pale", dip=False))
        band = [lead[9], lead[13], tip] + [trail[k] for k in (15, 12, 9, 6)] + \
               [(trail[6][0] + 1.8, trail[6][1] - 1.6), (lead[9][0] + 0.5, lead[9][1] + 1.0)]
        out += fill_poly(TT(band), angle=R - 60, spacing=1.2, p=0.3, paint="sepia", tone=tone if scale < 1 else "dense", soft=0.0,
                         inset=0.2)
        for k in (7, 10, 13):                                     # 羽尖散開
            p = trail[k]
            out.append(make(TT([p, (p[0] - 2.4 * scale, p[1] + 1.8 * scale)]), prof_leaf(0.24, 0.3, 0.15, 1.2),
                            "sepia", dip=False))
    body = TT(ellipse((0, 0), 5.2, 2.0, 0, 360, 0, 24))
    out.append(make(body[:13], prof_line(0.07, 0.05), "sepia", tone="mid", dip=True))
    out.append(make(body[12:], prof_line(0.05, 0.04), "sepia", tone="pale", dip=False))
    out.append(make(TT([(4.2, -0.8), (8.0, -2.6), (12.2, -3.8)]), prof_line(0.28, 0.2), "sepia", dip=False))
    out.append(dab(T((12.6, -3.6)), R, 1.8, 0.4, "sepia"))
    out.append(make(TT([(13.4, -3.6), (17.2, -2.8)]), prof_line(0.1, 0.03), "sepia", tone="mid", dip=False))
    out.append(dab(T((-5.8, 0.2)), R + 180, 3.2, 0.5, "sepia"))
    for dy in (0.3, 1.0):
        out.append(make(TT([(-4.5, dy), (-14.5, dy + 1.6)]), prof_line(0.06, 0.04), "sepia", dip=False))
    return tagged(out, "creature")


def cr_firefly():
    """螢火：七隻螢火蟲沿一條緩緩的弧線飄；每隻 = 極淡檸檬黃柔光 + 檸檬黃亮點 + 墨色小身子。"""
    pts = [spread(p) for p in [(12, 84), (17, 76), (14, 66), (22, 61), (29, 70), (26, 54), (33, 50)]]
    out = []
    for k, p in enumerate(pts):
        out.append(dab(p, 0, 4.6, 1.0, "lemon", tone="pale", soft=1.4, dip=(k == 0)))
    for p in pts:
        out.append(dot(p, 0.36, "lemon", "dense"))
    for k, p in enumerate(pts):
        out.append(dab(polar(p, -60 + k * 23, 1.1), -60 + k * 23, 1.4, 0.18, "sepia", dip=(k == 0)))
    return tagged(out, "creature")


# ================================================================ 地景 / 器物（新增，左下 x 6–40, y 104–148）
def g_rock():
    """石：寬扁的太湖石輪廓，三筆頓挫勾出；中間一道結構線；亮面極淡天藍青、暗面淡墨；苔點 + 小草。"""
    poly = [(6.5, 146), (7.5, 140.5), (10, 136.5), (14, 134), (16.5, 130), (21, 128.5), (24.5, 131), (29, 130),
            (33.5, 133), (36.5, 137.5), (38.5, 142), (39, 146)]
    out = []
    out += fill_poly([(21, 129.5), (24.5, 132), (29, 131), (33.5, 134), (36.5, 138.5), (38.3, 145.5), (18, 145.5),
                      (19, 137)], 80, 2.4, 0.5, "sepia", "pale")
    out += fill_poly([(8, 145.5), (8.5, 141), (11, 137.5), (15, 135), (17.5, 131), (20, 130), (19, 137), (18, 145.5)],
                     80, 2.4, 0.5, "sepia", "faint")
    for a, b, p0, p1 in [(0, 4, 0.32, 0.2), (4, 8, 0.26, 0.16), (8, 12, 0.22, 0.12)]:     # 分段勾，轉折處頓
        out.append(make(poly[a:b + 1], prof_line(p0, p1), "sepia", dip=(a == 0), reach=35, load=0.85))
    out.append(make([(21, 129), (19.5, 134), (18.5, 139), (19.5, 145.5)], prof_line(0.18, 0.06), "sepia", dip=False,
                    reach=30, load=0.8))
    out.append(make([(29, 130.5), (27, 134), (27.5, 138)], prof_line(0.12, 0.04), "sepia", tone="mid", dip=False))
    for x, y, L in [(32, 138, 3.5), (35, 141.5, 3), (24, 140, 3.5), (29, 142.5, 2.5)]:
        out.append(make([(x, y), (x - 1.2, y + L)], prof_leaf(0.2, 0.3, 0.1), "sepia", tone="mid", reach=10, load=0.55,
                        dip=False))
    out.append(make([(6, 146.5), (40, 146.5)], prof_leaf(0.12, 0.5, 0.03), "sepia", tone="pale", dip=False))
    for p in [(13, 134.2), (17.5, 129.6), (22.5, 129.2), (28, 130.4), (32, 132.2)]:
        out.append(dot(p, 0.32, "bronze", "dense", dip=(p[0] == 13)))
    for b, a, L in [(( 8, 146), -110, 6), ((9.5, 146), -75, 8), ((38.5, 146), -70, 6.5), ((37, 146), -100, 5)]:
        out.append(make(quad(b, polar(b, a + 10, L * 0.5), polar(b, a, L)), prof_line(0.18, 0.0, 0.6), "bronze",
                        tone="mid", dip=False))
    return tagged(out, "ground")


def g_pavilion():
    apex = (22, 109)
    out = fill_poly([(6, 147.5), (12, 139), (22, 136.5), (32, 139), (40, 147.5)], 0, 2.4, 0.55, "bronze", "faint", 0.5)
    roof = [(9, 119.5), (13, 117.5), (18, 113), apex, (26, 113), (31, 117.5), (35, 119.5)]
    out += fill_poly(roof, 0, 1.8, 0.4, "sepia", "pale", 0.1, inset=0.4)
    out.append(make([(7.5, 117.5), (9, 119.5), (16, 119.8)], prof_line(0.12, 0.2), "sepia", dip=True))
    out.append(make([(28, 119.8), (35, 119.5), (36.5, 117.5)], prof_line(0.2, 0.1), "sepia", dip=False))
    out.append(make([(9, 119.5), (14, 116.5), (19, 111.5), apex], prof_line(0.1, 0.16), "sepia", dip=False))
    out.append(make([apex, (25, 111.5), (30, 116.5), (35, 119.5)], prof_line(0.16, 0.1), "sepia", dip=False))
    out.append(make([(16, 119.8), (28, 119.8)], prof_line(0.18, 0.18), "sepia", dip=False))
    out.append(line([(22, 109), (22, 106.5)], 0.12, 0.06, dip=False))
    for x in (12.5, 19, 25, 31.5):
        out.append(line([(x, 120.5), (x, 134)], 0.14, 0.12, dip=False))
    out.append(line([(12.5, 129), (31.5, 129)], 0.07, 0.07, "sepia", "mid", dip=False))
    out.append(line([(9.5, 134.5), (34.5, 134.5)], 0.2, 0.18, dip=False))
    out.append(line([(11, 136.5), (33, 136.5)], 0.1, 0.1, "sepia", "mid", dip=False))
    return tagged(out, "ground")


def g_boat():
    hull_bot = quad((7, 131.5), (22, 141.5), (37.5, 129.5), 24)
    hull_top = quad((7, 131.5), (22, 135.5), (37.5, 129.5), 24)
    out = fill_poly(hull_top + hull_bot[::-1], 0, 1.8, 0.4, "sepia", "pale", 0.1, inset=0.3)
    cabin = ellipse((21, 134.5), 6.5, 7.0, 180, 360, 0, 16)
    out += fill_poly(cabin, 90, 1.6, 0.35, "bronze", "pale", 0.1, inset=0.3)
    out.append(make(hull_bot, prof_line(0.3, 0.18), "sepia", dip=True))
    out.append(make(hull_top, prof_line(0.12, 0.1), "sepia", dip=False))
    out.append(make(cabin, prof_line(0.14, 0.1), "sepia", dip=False))
    for x in (17, 21, 25):
        out.append(line([(x, 128.2 + abs(x - 21) * 0.25), (x, 134.6)], 0.05, 0.05, "sepia", "mid", dip=False))
    out.append(line([(33.5, 131), (39, 108)], 0.1, 0.06, dip=False))
    for y, x0, x1 in [(140.5, 6, 18), (143.5, 14, 30), (141.5, 27, 39), (146, 9, 21)]:
        out.insert(0, make(quad((x0, y), ((x0 + x1) / 2, y - 0.6), (x1, y)), prof_leaf(0.16, 0.5, 0.04, 0.8), "sky",
                           tone="pale", dip=(y == 140.5)))
    return tagged(out, "ground")


def g_teaset():
    pc = (17, 133)
    body = ellipse(pc, 7.5, 5.8, 0, 360, 0, 30)
    out = fill_poly(body, 70, 1.9, 0.45, "sky", "pale", 0.25)
    cup_c = (32.5, 141)
    cup = [(28.5, 138.5), (36.5, 138.5), (35.5, 142.5), (33.5, 144), (31.5, 144), (29.5, 142.5)]
    out += fill_poly(cup, 0, 1.6, 0.35, "sky", "pale", 0.2, inset=0.2)
    out.append(make(ellipse(pc, 7.5, 5.8, 175, 365, 0), prof_line(0.12, 0.16), "sepia", dip=True))
    out.append(make(ellipse(pc, 7.5, 5.8, 5, 175, 0), prof_line(0.16, 0.1), "sepia", tone="mid", dip=False))
    out.append(make(ellipse((pc[0], pc[1] - 5.2), 3.2, 1.0, 0, 360, 0, 16), prof_line(0.07, 0.07), "sepia", dip=False))
    out.append(dot((pc[0], pc[1] - 7.0), 0.25))
    out.append(make([(24, 131.5), (27.5, 129.5), (29.5, 125.5)], prof_line(0.2, 0.1), "sepia", dip=False))
    out.append(make([(10, 130), (6.8, 129.5), (6.5, 134), (9.8, 136)], prof_line(0.12, 0.12), "sepia", dip=False))
    out.append(make([cup[0], cup[1]], prof_line(0.07, 0.07), "sepia", dip=False))
    out.append(make(cup[1:] + [cup[0]], prof_line(0.12, 0.08), "sepia", dip=False))
    for x in (31.5, 34):
        out.append(make([(x, 136.5), (x - 1.0, 134), (x + 0.6, 131), (x - 0.4, 128)], prof_line(0.05, 0.01),
                        "sepia", tone="pale", dip=False))
    out.append(make([(5.5, 145.5), (39, 145.5)], prof_line(0.1, 0.03), "sepia", tone="pale", dip=False))
    return tagged(out, "ground")


def g_lantern():
    lc = (31.5, 126)
    body = ellipse(lc, 6.2, 7.5, 0, 360, 0, 30)
    out = fill_poly(body, 90, 1.9, 0.48, "scarlet", "mid", 0.2)
    for dx in (-3.2, 0, 3.2):
        rib = [(lc[0] + dx * math.cos(math.radians(a)) * 1.0, lc[1] + 7.2 * math.sin(math.radians(a)))
               for a in range(-80, 81, 10)]
        out.append(make(rib, prof_line(0.08, 0.08), "scarlet", tone="dense", dip=(dx == -3.2)))
    out.append(line([(8, 147.5), (17, 128), (30, 107.5)], 0.2, 0.1, dip=True))
    out.append(line([(29.8, 108.2), (31.5, 117.8)], 0.05, 0.05, dip=False))
    out.append(line([(28.5, 118.6), (34.5, 118.6)], 0.28, 0.28, dip=False))
    out.append(line([(28.5, 133.5), (34.5, 133.5)], 0.28, 0.28, dip=False))
    for dx in (-0.8, 0, 0.8):
        out.append(line([(lc[0] + dx, 134.5), (lc[0] + dx * 1.6, 141)], 0.07, 0.02, dip=False))
    return tagged(out, "ground")


def g_ripples():
    c = (22, 131)
    out = []
    for k, r in enumerate((3.5, 7.5, 12, 17)):
        tone = ["mid", "mid", "pale", "pale"][k]
        for a0, a1 in [(200, 330), (20, 160)]:
            a0 += k * 9
            a1 -= k * 5
            out.append(make(ellipse(c, r, r * 0.34, a0, a1, 0), prof_leaf(0.22 - k * 0.03, 0.5, 0.03, 0.8), "sky",
                            tone=tone, dip=(a0 < 220 and k % 2 == 0)))
    out.insert(0, dab((c[0] - 0.6, c[1] - 0.3), 20, 2.8, 0.55, "scarlet", tone="mid"))
    out.insert(0, dab((c[0] + 1.6, c[1] + 0.2), -15, 2.4, 0.5, "scarlet", tone="pale"))
    return tagged(out, "ground")


def g_bridge():
    deck = quad((6, 125), (22, 115.5), (39.5, 125), 24)
    arch = quad((11, 136), (22, 119.5), (33, 136), 24)
    side = deck + [(39.5, 136), (33, 136)] + arch[::-1] + [(11, 136), (6, 136)]
    out = fill_poly(side, 80, 2.0, 0.45, "sepia", "faint", 0.3)
    for y, x0, x1, tone in [(138.5, 5, 14, "pale"), (139, 30, 40, "pale"), (142.5, 9, 35, "faint"), (146, 6, 26, "faint")]:
        out.append(make([(x0, y), (x1, y - 0.2)], prof_leaf(0.2, 0.5, 0.04, 0.8), "sky", tone=tone, dip=(y == 138.5)))
    refl = quad((12, 137.5), (22, 145.5), (32, 137.5), 16)
    out.append(make(refl, prof_leaf(0.16, 0.5, 0.03, 0.8), "sky", tone="faint", soft=0.3))
    out.append(make(deck, prof_line(0.22, 0.22), "sepia", dip=True))
    out.append(make(arch, prof_line(0.26, 0.26), "sepia", dip=False))
    rail = [(x, y - 2.8) for x, y in deck[2:-2]]
    out.append(make(rail, prof_line(0.08, 0.08), "sepia", tone="mid", dip=False))
    for i in range(2, 23, 4):
        x, y = deck[i]
        out.append(line([(x, y), (x, y - 2.8)], 0.08, 0.08, "sepia", "mid", dip=False))
    out.append(line([(6, 125), (5.5, 136)], 0.14, 0.1, dip=False))
    out.append(line([(39.5, 125), (40, 136)], 0.14, 0.1, dip=False))
    return tagged(out, "ground")


def g_umbrella():
    apex = (24.5, 111.5)
    rim = [(8, 125), (12, 128.5), (17, 130.5), (22, 131.5), (27, 131), (32, 129), (37, 125.5), (39.5, 122)]
    out = []
    for k, p in enumerate(rim):
        prev = rim[k - 1] if k else p
        nxt = rim[k + 1] if k + 1 < len(rim) else p
        for q in (p, ((p[0] + nxt[0]) / 2, (p[1] + nxt[1]) / 2)):
            if q == p and k == len(rim) - 1:
                pass
            out.append(make([apex, q], lambda t: 0.25 + 0.6 * t, "scarlet", tone="mid", soft=0.2, dip=(k % 3 == 0)))
    for k, p in enumerate(rim):
        out.append(line([apex, p], 0.04, 0.05, "sepia", "mid", dip=(k == 0)))
    for a, b in zip(rim, rim[1:]):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 0.9)
        out.append(make([a, m, b], prof_line(0.07, 0.07), "sepia", dip=False))
    out.append(line([(apex[0] - 0.5, apex[1] - 0.3), (apex[0] - 1.2, apex[1] - 3.5)], 0.14, 0.08, dip=False))
    out.append(make([(23.5, 131), (25.5, 141), (26.8, 146), (28.5, 147.5), (29.8, 146.2)], prof_line(0.2, 0.16),
                    "sepia", dip=False))
    out.append(make([(5.5, 147.8), (39, 147.8)], prof_line(0.08, 0.02), "sepia", tone="pale", dip=False))
    return tagged(out, "ground")


def g_hut():
    out = fill_poly([(5.5, 147.5), (12, 141), (24, 139.5), (36, 141), (40, 147.5)], 0, 2.2, 0.5, "bronze", "faint", 0.5)
    roof = [(7, 124.5), (13.5, 113), (30, 113), (36, 124.5)]
    out += fill_poly(roof, 0, 1.9, 0.45, "lemon", "pale", 0.2)
    out += fill_poly([(19.5, 131), (24.5, 131), (24.5, 140.5), (19.5, 140.5)], 90, 1.5, 0.3, "sepia", "mid", 0.0,
                     inset=0.2)
    out += fill_poly([(27.5, 128), (31, 128), (31, 131.5), (27.5, 131.5)], 0, 1.2, 0.25, "sepia", "pale", 0.0, inset=0.2)
    out.append(make([(6.5, 125), (13.5, 112.8), (30, 112.8), (36.5, 125)], prof_line(0.16, 0.12), "sepia", dip=True))
    out.append(make([(6.5, 125), (36.5, 125)], prof_line(0.12, 0.12), "sepia", tone="mid", dip=False))
    for i in range(9):                                           # 茅草
        x = 11 + i * 2.6
        out.append(make([(x, 114), (x - 1.2, 119), (x - 2.0, 124)], prof_line(0.06, 0.02), "sepia", tone="mid",
                        dip=False))
    out.append(line([(11, 125.5), (11, 140.5)], 0.14, 0.12, dip=False))
    out.append(line([(33, 125.5), (33, 140.5)], 0.14, 0.12, dip=False))
    out.append(line([(9.5, 141), (35, 141)], 0.18, 0.1, dip=False))
    out.append(make([(28, 112.5), (29.5, 108), (27.5, 104.5), (29.5, 101)], prof_line(0.05, 0.01), "sepia",
                    tone="faint", soft=0.3, dip=False))
    return tagged(out, "ground")
