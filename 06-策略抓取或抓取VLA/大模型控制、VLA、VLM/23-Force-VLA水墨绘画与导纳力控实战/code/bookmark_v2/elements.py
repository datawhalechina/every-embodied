"""素材庫：天色 / 植物 / 小生靈 + 組合器。

書籤內芯 54.5 x 173 mm（見 layout.py）。素材在「設計座標」裡寫（沿用 80 x 155 時期的數字），
渲染時才換到畫幅：天色、小生靈等比縮放到左上、左中；植物用 LY.P() 映射竿 / 莖 / 枝的骨架（橫向收窄、
縱向全高），葉、花等細部長度用 LY.D()。

設計座標裡的分區：
  SKY      左上圓區   中心 (22, 27)  r = 13
  CREATURE 左中矩形   x 7–36, y 48–90（燕、歸鳥等成群的，在新畫幅裡縱向再拉開 layout.spread 倍）
  GROUND   左下矩形   x 6–40, y 104–148
植物葉片若伸入這些區（換到畫幅座標後）、印章區、掛繩孔，會自動刪掉。

植物都帶 seed：同一個選項每次畫出來都不一樣。
"""
import math
import sys
from pathlib import Path

import numpy as np

import hero as H
import layout as LY
from painter import Canvas, make, cubic, quad, polar, chaikin, prof_leaf, prof_bone, prof_line

OUT = Path(__file__).parent / "out"
SKY_C, SKY_R = LY.DESIGN_SKY_C, LY.DESIGN_SKY_R          # 設計座標：天色素材以此為中心
CREATURE = LY.DESIGN_CREATURE
GROUND = LY.DESIGN_GROUND


def __getattr__(name):
    if name == "SEAL":                                   # 觀眾自己蓋章的建議位置（畫幅座標，預覽用）
        return LY.get().seal
    raise AttributeError(name)


def rng_set(seed):
    H.rng = np.random.default_rng(seed)


def jit(a=1.0):
    return H.jit(a)


def tagged(strokes, tag):
    for s in strokes:
        s.tag = tag
    return strokes


# ================================================================ 區域檢查
def _inside(p, margin=0.0, lay=None):
    lay = lay or LY.get()
    x, y = p
    c, r = lay.sky_zone
    if math.dist(p, c) < r + margin:
        return True
    for x0, y0, x1, y1 in (lay.creature_zone, lay.ground_zone):
        if x0 - margin < x < x1 + margin and y0 - margin < y < y1 + margin:
            return True
    sx, sy, ss = lay.seal
    return sx - 2 < x < sx + ss + 2 and sy - 2 < y < sy + ss + 2


def root(strokes, lay=None):
    """從地上長出的植物：整株上下平移，讓墨的最下緣（含筆寬）正好落在畫框底。"""
    from painter import brush_width
    lay = lay or LY.get()
    if not lay.box or not strokes:
        return strokes
    low = max(p[1] + brush_width(w) / 2 for st in strokes for p, w in zip(st.pts, st.press))
    dy = lay.box[3] - 0.02 - low
    for st in strokes:
        st.pts = [(x, round(y + dy, 2)) for x, y in st.pts]
    return strokes


def keep_out(strokes, margin=-3.5, frac=0.35, grounded=True):
    """植物收尾：筆壓按版面微調；從地上長的（grounded）根部對齊框底；
    允許輕微遮擋：只有一筆有超過 frac 的長度伸入『核心區』（各區向內縮 3.5mm）才刪；
    碰到掛繩孔的一律刪。有畫框的版面（書籤）裡，骨架筆（竹竿、梅枝、長於 30 mm 的莖 / 葉 / 柳絲）不因分區刪除——
    畫面窄，莖從小生靈、地景後面穿過是常態，刪了反而斷成幾截；只刪葉、花瓣、松針這類小筆。"""
    lay = LY.get()
    strokes = LY.press_scale(strokes, lay)
    if grounded:
        strokes = root(strokes, lay)
    if lay.hole:
        strokes = [s for s in strokes if not any(LY.in_hole(p, 1.0, lay) for p in s.pts)]

    def protected(s):
        return bool(lay.box) and (s.solid or sum(math.dist(a, b) for a, b in zip(s.pts, s.pts[1:])) > 30)

    if lay.box:                                          # 小筆（葉、花瓣、針）出框就整筆不畫；骨架筆由 guard 截齊
        strokes = [s for s in strokes if protected(s) or math.dist(s.pts[0], s.pts[-1]) > 22
                   or all(LY.in_box(p, 0.3, lay) for p in s.pts)]
    if not lay.zones:
        return strokes

    if lay.box:
        margin = min(margin, -5.0)                       # 窄畫框：核心區再內縮一點，植物少被刪
    return [s for s in strokes if protected(s) or sum(_inside(p, margin, lay) for p in s.pts) < frac * len(s.pts)]


# ================================================================ 天色（Q1）
def sky_sunset():
    c, r = SKY_C, 8.8
    return tagged(H.sun(c, r) + H.sun_glow(c, r), "sky")


def sky_moon():
    """明月：月亮本身用淡檸檬黃濕畫成一個飽滿的圓（中心略濃），外面只留一圈很淡、很窄的紫群青月暈。"""
    c, r = SKY_C, 7.6
    out = []
    ring = [polar(c, a, r + 1.8 + 0.4 * math.sin(math.radians(a * 3))) for a in range(90, 90 + 368, 8)]
    out.append(make(ring, lambda t: 0.55, "violet", tone="faint", soft=1.3, reach=400, dip=True))
    rim = [polar(c, a, r - 1.0) for a in range(200, 200 + 368, 10)]                      # 月輪
    out.append(make(rim, lambda t: 0.5, "lemon", tone="pale", soft=0.6, reach=400, dip=True))
    for dy in (-4.2, -1.4, 1.4, 4.2):                                                    # 月內來回填
        dx = math.sqrt(max(0.0, (r - 1.6) ** 2 - dy ** 2))
        out.append(make([(c[0] - dx, c[1] + dy), (c[0] + dx, c[1] + dy)], lambda t: 0.72, "lemon", tone="pale",
                        soft=0.8, reach=400, dip=False))
    out.append(make([(c[0] - 2.6, c[1] - 0.4), (c[0] + 2.4, c[1] + 0.2)], lambda t: 0.8, "lemon", tone="mid",
                    soft=1.0, dip=False))                                                # 中心略亮
    return tagged(out, "sky")


def sky_clouds():
    """流雲：三道兩頭尖的淡天藍青長筆，上下錯開，濕中濕。"""
    c = SKY_C
    out = []
    for dx, dy, L, tone in [(-2, -5, 26, "pale"), (4, 1, 30, "pale"), (-4, 7, 20, "faint")]:
        p0 = (c[0] + dx - L / 2, c[1] + dy)
        p1 = (c[0] + dx + L / 2, c[1] + dy - 0.8)
        mid = ((p0[0] + p1[0]) / 2, p0[1] - 1.4)
        out.append(make(quad(p0, mid, p1, 20), prof_leaf(0.55, 0.3, 0.04, 1.6), "sky", tone=tone, soft=0.6,
                        reach=200, dip=True))
    out.append(make([(c[0] - 6, c[1] - 4.5), (c[0] + 4, c[1] - 5.2)], prof_leaf(0.5, 0.5, 0.1, 1.0), "lemon",
                    tone="faint", soft=1.0))
    return tagged(out, "sky")


def sky_dawn():
    """朝霞：小小的檸檬黃初日 + 兩道淡猩紅霞光橫過。"""
    c = SKY_C
    out = []
    ring = [polar((c[0] + 2, c[1] - 3), a, 4.3) for a in range(0, 361, 15)]
    out.append(make(ring, lambda t: 0.75, "lemon", tone="mid", soft=0.5, reach=200))
    out.append(make([(c[0] - 0.5, c[1] - 3), (c[0] + 4.5, c[1] - 3)], lambda t: 0.9, "lemon", tone="mid", soft=0.6,
                    dip=False))
    for dy, L, tone in [(3.5, 24, "pale"), (8.0, 18, "faint")]:
        p0, p1 = (c[0] - L / 2 - 2, c[1] + dy), (c[0] + L / 2 + 2, c[1] + dy - 1.5)
        out.append(make(quad(p0, ((p0[0] + p1[0]) / 2, p0[1] + 0.8), p1), prof_leaf(0.8, 0.4, 0.1, 0.8), "scarlet",
                        tone=tone, soft=0.9, reach=200))
    return tagged(out, "sky")


SKIES = {"A": ("夕陽", sky_sunset), "B": ("明月", sky_moon), "C": ("流雲", sky_clouds), "D": ("朝霞", sky_dawn)}


# ================================================================ 植物（Q2）
def plant_bamboo(seed):
    rng_set(seed)
    lay, _ = LY.get().plant("竹")
    P, D, ds = lay.P, lay.D, lay.ds
    S = []
    H.WIND = 22 + jit(8)
    # 遠竹（青銅綠，最遠）
    fx = 41 + jit(1.5)
    sc, at_c = H.stalk(P((fx, 156)), P((fx - 0.5, 138)), P((fx + 1.5, 120)), P((fx + 2.5, 100 + jit(4))),
                       [0, .22, .45, .66, .85, 1], 0.36, 0.26, tone="pale", tag="plant", paint="bronze")
    S += sc
    for t, ang, Lb in [(1.0, -60, 6), (.85, -30, 8), (.45, -15, 7)]:
        br, lv = H.wind_branch(tuple(at_c(t)), ang + jit(8), D(Lb), tone="pale", tag="plant", size=0.8 * ds,
                               leaves=(0.6, 1.0), n_leaf=(2, 3), back=True, paint="bronze")
        S += br + lv
    n_far = len(S)
    # 中竹（中墨）
    bx = 66 + jit(1.5)
    sb, at_b = H.stalk(P((bx, 156)), P((bx + 0.5, 130)), P((bx - 3, 108)), P((bx - 4, 84 + jit(5))),
                       [0, .18, .36, .53, .69, .85, .95], 0.46, 0.32, tone="mid", tag="plant")
    S += sb
    back = []
    for t, ang, Lb in [(.95, -55, 7), (.85, -40, 9), (.53, -30, 8)]:
        br, lv = H.wind_branch(tuple(at_b(t)), ang + jit(8), D(Lb), tone="pale", tag="plant", size=0.85 * ds,
                               leaves=(0.6, 1.0), n_leaf=(2, 3), back=True)
        S += br; back += lv
    for o, ang, Lb in [((50, 58), -35, 12), ((46, 100), -20, 10)]:
        br, lv = H.wind_branch(P((o[0] + jit(2), o[1] + jit(3))), ang, D(Lb), tone="pale", tag="plant",
                               size=0.9 * ds, leaves=(0.5, 1.0), n_leaf=(2, 3), back=True)
        S += br; back += lv
    S += back
    n_mid = len(S)
    # 近竹（濃墨）：竿頂位置、彎度隨機
    top = (42 + jit(2.5), 16 + jit(2))
    sa, at_a = H.stalk(P((50 + jit(2), 157)), P((53 + jit(2), 118)), P((41 + jit(3), 74)), P(top),
                       [0, .1, .21, .32, .43, .53, .62, .71, .79, .86, .92, .96, 1], 0.72, 0.30)
    top = P(top)
    S += sa
    front = []
    specs = [(.96, -55, 8, ((0.6, 1.0), (2, 3)), 0.8), (.92, -40, 13, ((0.45, 0.8, 1.0), (2, 2, 3)), 0.95),
             (.86, -25, 17, ((0.4, 0.7, 1.0), (2, 3, 3)), 1.0), (.79, -15, 16, ((0.5, 0.8, 1.0), (2, 2, 3)), 1.0),
             (.71, -10, 13, ((0.6, 1.0), (2, 3)), 0.95), (.62, 0, 10, ((0.7, 1.0), (2, 2)), 0.9),
             (.43, 5, 12, ((0.6, 1.0), (2, 3)), 0.95), (.32, 10, 9, ((1.0,), (3,)), 0.85)]
    rng = np.random.default_rng(seed + 100)
    keep = sorted(rng.choice(len(specs), size=6, replace=False))           # 每次隨機挑 6 根枝
    for i in keep:
        t, ang, Lb, lv_spec, size = specs[i]
        br, lv = H.wind_branch(tuple(at_a(t)), ang + jit(6), D(Lb * (1 + jit(0.15))), leaves=lv_spec[0],
                               n_leaf=lv_spec[1], size=size * ds)
        S += br; front += lv
    S += front
    S += [H.leaf(top, -70 + jit(5), D(8), 0.42, -0.12, dip=True), H.leaf(top, -40, D(9), 0.42, -0.1)]
    if lay.flat:            # 單一濃度：淡墨分不出遠近 → 不畫最遠的淡綠竹，中竹改用青銅綠（用顏色拉開前後）
        for st in S[n_far:n_mid]:
            st.paint = "bronze"
        S = S[n_far:]
    return keep_out(tagged(S, "plant"))


def _orchid_prof(turn=0.58):
    """蘭葉『螳螂肚』：細起 → 鼓 → 轉折處收細 → 再鼓 → 出鋒。"""
    def f(t):
        p = 0.08 + 0.3 * math.sin(math.pi * min(1, t / 0.9)) ** 0.7
        p *= 1 - 0.5 * math.exp(-((t - turn) / 0.07) ** 2)
        if t > 0.85:
            p *= max(0.0, (1 - t) / 0.15) ** 0.8
        return p
    return f


def plant_orchid(seed):
    rng_set(seed)
    lay, _ = LY.get().plant("蘭")
    P, D = lay.P, lay.D
    S = []
    B = (54 + jit(2), 150)
    leaves = [  # (控制點1, 控制點2, 葉尖, 濃淡)  —— 相對位置手工設計，再加隨機擾動
        ((50, 96), (36, 48), (35, 60), "dense"),      # 主葉：向左上挑起，葉尖回垂
        ((64, 104), (78, 66), (71, 76), "dense"),     # 右上挑起回垂
        ((60, 118), (77, 102), (73, 124), "mid"),     # 右低垂
        ((46, 124), (34, 112), (33, 128), "mid"),     # 左低垂
        ((46, 112), (58, 72), (67, 60), "dense"),     # 與主葉交叉成『鳳眼』
        ((56, 120), (50, 96), (43, 88), "mid"),
        ((58, 132), (68, 127), (72, 137), "mid"),
        ((56, 100), (51, 56), (61, 22), "dense"),     # 高挑葉：直上，葉尖微微右傾
        ((49, 104), (40, 60), (46, 30), "mid"),       # 高挑葉：向左上，再收回
    ]
    color_strokes, ink = [], []
    for c1, c2, tip, tone in leaves:
        j = lambda p: (p[0] + jit(2.5), p[1] + jit(3))
        b = (B[0] + jit(2.5), B[1] + jit(0.8))
        pts = cubic(P(b), P(j(c1)), P(j(c2)), P(j(tip)), 50)
        color_strokes.append(make(pts, _orchid_prof(0.55 + jit(0.08)), "violet", tone=tone, dip=True, reach=400))
    PB = P(B)
    for a in (-100, -70):                         # 根部短鞘葉
        color_strokes.append(make([PB, polar(PB, a + jit(8), D(5))], prof_leaf(0.4, 0.4, 0.15), "violet",
                                  tone="dense"))
    # 花莖（淡青銅綠）+ 花（淡檸檬黃瓣、猩紅點、墨點心）
    stem = cubic(P((B[0] - 3, 150)), P((B[0] - 4, 112)), P((B[0] - 13 + jit(2), 84)),
                 P((B[0] - 11 + jit(2), 54 + jit(3))), 40)
    color_strokes.append(make(stem, prof_line(0.16, 0.08), "bronze", tone="mid", dip=True))
    petals, hearts = [], []
    for k, (ti, side) in enumerate([(0.55, 1), (0.7, -1), (0.85, 1), (1.0, -1)]):
        c = stem[min(len(stem) - 1, int(ti * (len(stem) - 1)))]
        fc = (c[0] + D(side * 2.2), c[1] - D(1.0))
        face = -90 + side * 35 + jit(10)
        for da, Lp in [(-62, 5.6), (-8, 6.2), (52, 5.4), (118, 4.2)]:
            Lp = D(Lp)
            petals.append(make(quad(fc, polar(fc, face + da + 14 * side, Lp * 0.55), polar(fc, face + da, Lp), 10),
                               prof_leaf(0.3, 0.3, 0.12, 1.3), "violet", tone="faint", soft=0.1, dip=(da == -62)))
        hearts.append(make([fc, polar(fc, face + 60, D(1.6))], prof_leaf(0.22, 0.4, 0.1), "lemon", tone="mid"))
        for dd in ((-0.9, -0.4), (0.9, -0.4), (0, 0.7)):                 # 點心：三點
            p = (fc[0] + D(dd[0]), fc[1] + D(dd[1]))
            ink.append(make([p, (p[0] + 0.3, p[1] + 0.5)], lambda t: 0.14, "sepia", tone="dense", dip=(dd[0] < 0)))
    S = petals + color_strokes + hearts + ink
    return keep_out(tagged(S, "plant"))


def plant_plum(seed):
    """寫梅：枝分段寫，每段一筆直筆、轉折處頓筆 → 枝有骨力；老幹兩筆（濃 + 淡）並寫帶飛白。
    先畫花（猩紅），再寫枝避讓，最後點蕊、點苔。"""
    rng_set(seed)
    J = lambda p, a=1.8: (p[0] + jit(a), p[1] + jit(a))
    limbs = [  # (折線各點, 起筆壓, 收筆壓)
        ([(72, 157), J((64, 136)), J((66, 118)), (60, 104)], 1.0, 0.7),
        ([(60, 104), J((55, 92)), J((58, 80)), (53, 66)], 0.6, 0.4),
        ([(53, 66), J((49, 54)), J((53, 42)), (50, 30)], 0.42, 0.18),
        ([(50, 30), (47, 20)], 0.16, 0.04),
        ([(64, 116), J((70, 104)), (74, 90)], 0.34, 0.1),
        ([(57, 86), J((49, 84)), (43, 76)], 0.3, 0.08),
        ([(54, 70), J((62, 60)), (67, 46)], 0.24, 0.06),
        ([(52, 46), (44, 41)], 0.16, 0.05),
        ([(66, 130), J((58, 126)), (50, 129)], 0.26, 0.08),
    ]
    lay = LY.get()
    P, D = lay.P, lay.D
    limbs = [([P(p) for p in pts], p0, p1) for pts, p0, p1 in limbs]
    ink, blossoms, dots = [], [], []
    for li, (pts, p0, p1) in enumerate(limbs):
        n = len(pts) - 1
        for k in range(n):                                      # 每段一筆，壓力逐段遞減
            a, b = pts[k], pts[k + 1]
            pa = p0 + (p1 - p0) * k / n
            pb = p0 + (p1 - p0) * (k + 1) / n
            prof = (lambda t, pa=pa, pb=pb: (pa + (pb - pa) * t) * (0.8 + 0.2 * min(1, t / 0.12)))
            if k > 0:                                            # 與上一段留極小縫，避免接頭積墨成黑點
                d = np.subtract(b, a); d = d / (np.linalg.norm(d) + 1e-9)
                a = tuple(np.add(a, d * (0.35 + 0.5 * pa)))
            ink.append(make([a, b], prof, "sepia", tone="dense", dip=(k == 0), reach=45 if p0 > 0.5 else 90,
                            load=0.95, solid=True))
            if li == 0:                                          # 老幹第二筆：淡墨、偏右，乾筆
                off = (D(1.3), D(0.2))
                ink.append(make([(a[0] + off[0], a[1] + off[1]), (b[0] + off[0], b[1] + off[1])],
                                lambda t, pa=pa: pa * 0.8, "sepia", tone="mid", dip=False, reach=22, load=0.7,
                                solid=True))
    for p in [(67, 126), (62, 140), (57, 97), (56, 82), (51, 58)]:   # 苔點
        q = P(J(p, 1.0))
        dots.append(make([q, (q[0] + 0.4, q[1] + 0.2)], prof_leaf(0.22, 0.4, 0.1, 0.8), "sepia", dip=False))
    flowers = [((48, 22), "bud"), ((52, 31), "full"), ((45, 42), "side"), ((56, 46), "full"), ((66, 49), "full"),
               ((68, 43), "bud"), ((61, 60), "side"), ((50, 64), "full"), ((44, 78), "full"), ((41, 74), "bud"),
               ((72, 92), "full"), ((70, 101), "side"), ((61, 82), "bud"), ((52, 127), "full"), ((48, 131), "bud"),
               ((58, 109), "full"), ((54, 54), "bud")]
    for c, kind in flowers:
        c = P(J(c, 1.0))
        tone = ["pale", "mid", "mid", "dense"][int(H.rng.integers(4))]
        if kind == "bud":
            blossoms.append(make([c, (c[0] + 0.3, c[1] - 0.5)], lambda t: 0.4, "scarlet", tone="dense", dip=False))
            dots.append(make([(c[0] - 0.1, c[1] + D(1.2)), (c[0] + 0.2, c[1] + D(1.6))], lambda t: 0.18, "sepia",
                             dip=False))
            continue
        rot = jit(36)
        angs = [rot + k * 72 for k in range(5)] if kind == "full" else [rot - 50, rot - 90, rot - 130]
        for i, a in enumerate(angs):                             # 每瓣一下『按—提』的圓點
            blossoms.append(make([polar(c, a, D(1.1)), polar(c, a + 25, D(1.5))], lambda t: 0.48, "scarlet",
                                 tone=tone, dip=(i == 0), soft=0.1))
        n_st = 5 if kind == "full" else 3
        for i in range(n_st):                                    # 花蕊：極細絲 + 小點
            a = -90 + (i - (n_st - 1) / 2) * 32 + jit(8)
            tip = polar(c, a, D(1.8))
            dots.append(make([polar(c, a, 0.3), tip], prof_line(0.04, 0.02), "sepia", dip=False))
            dots.append(make([tip, (tip[0] + 0.1, tip[1] + 0.1)], lambda t: 0.07, "sepia", dip=False))
    return keep_out(tagged(blossoms + ink + dots, "plant"))


def plant_reed(seed):
    """蘆葦：墨莖被風吹彎；蘆花 = 暖色濕染底 + 一束下垂的淡墨細絲；青銅綠長葉，有的折斷。"""
    rng_set(seed)
    lay = LY.get()
    P, D = lay.P, lay.D
    color, ink = [], []
    stems = []
    for k, (bx, top) in enumerate([(50, (56, 34)), (54, (63, 46)), (46, (47, 28)), (58, (68, 64)), (52, (57, 60))]):
        b = (bx + jit(1.5), 156)
        t = (top[0] + jit(2), top[1] + jit(3))
        pts = cubic(P(b), P((b[0] + 0.5, b[1] - 45)), P((t[0] - 3, t[1] + 30)), P(t), 40)
        stems.append(pts)
        ink.append(make(pts, prof_line(0.2, 0.08), "sepia", tone="dense" if k < 3 else "mid", dip=True, reach=300))
    for k, pts in enumerate(stems[:4]):
        # 蘆花 = 莖頂最後 ~22mm：暖色濕染打底 + 沿軸交錯的兩頭尖短撇（順風向上斜出）
        n = len(pts)
        seg = pts[int(n * 0.72):]
        color.append(make(seg, prof_leaf(0.9, 0.45, 0.3, 0.7), "lemon", tone="pale", soft=0.9, dip=True))
        color.append(make(seg[len(seg) // 3:], prof_leaf(0.55, 0.5, 0.2, 0.8), "scarlet", tone="faint", soft=1.0))
        for i in range(1, len(seg) - 1):
            p = seg[i]
            q = seg[i + 1]
            ang = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
            frac = i / len(seg)
            side = 1 if i % 2 else -1
            ln = D(3.6 * (1 - 0.6 * frac) + jit(0.4))
            ink.append(make([p, polar(p, ang + side * 32 + 6 + jit(6), ln)], prof_leaf(0.13, 0.25, 0.04, 1.2),
                            "sepia", tone="dense" if k < 2 else "mid", dip=(i == 1)))
    for k, (b, c1, tip, fold) in enumerate([
        ((50, 154), (44, 120), (38, 104), None), ((53, 154), (62, 122), (70, 100), (74, 114)),
        ((48, 154), (42, 138), (36, 134), None), ((56, 154), (66, 136), (74, 126), None),
        ((51, 154), (54, 118), (57, 92), (64, 102))]):
        tipj = P((tip[0] + jit(2), tip[1] + jit(3)))
        pts = quad(P(b), P(c1), tipj, 30)
        color.append(make(pts, prof_leaf(0.48, 0.3, 0.15, 1.0) if not fold else prof_line(0.45, 0.25), "bronze",
                          tone="dense" if k % 2 == 0 else "mid", dip=True, reach=300))
        if fold:
            color.append(make([tipj, P(fold)], prof_line(0.3, 0.0, tail=0.6), "bronze", tone="mid"))
    if lay.flat:            # 單一濃度：蘆花底下的檸檬黃 / 猩紅暈染不畫，只留墨線蘆花
        color = [st for st in color if st.paint not in ("lemon", "scarlet")]
    return keep_out(tagged(color + ink, "plant"))


PLANTS = {"A": ("竹", plant_bamboo), "B": ("蘭", plant_orchid), "C": ("梅", plant_plum), "D": ("蘆葦", plant_reed)}


# ================================================================ 小生靈（Q3）
def spread(p):
    """小生靈群：在設計座標裡以小生靈區中線為軸縱向拉開（修長畫幅裡，群裡個體不再擠在一起）。"""
    k = LY.get().spread
    cy = LY.DESIGN_CREATURE_CY
    return (p[0], cy + (p[1] - cy) * k) if k != 1.0 else p


def grow(s, ref=1.0):
    """群裡較小的個體向最大個體 ref 靠攏：尺寸差只保留 layout.small（真筆畫太小會糊成一團）。"""
    keep = LY.get().small
    return s if keep == 1.0 else ref - (ref - s) * keep


def cr_swallows():
    SW1, SW2 = (spread((26.0, 66.0)), 205), (spread((15.0, 80.0)), 210)
    s2 = grow(0.8)
    return tagged(H.swallow_throat(*SW1, 1.0) + H.swallow_throat(*SW2, s2) + H.swallow(*SW1, 1.0)
                  + H.swallow(*SW2, s2), "creature")


def cr_dragonfly():
    """紅蜻蜓：淡天藍青四翅（濕）+ 猩紅腹 + 墨色頭胸、眼、翅脈。"""
    c, heading = (22.0, 72.0), -25.0
    d = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
    out = []
    thorax = np.array(c)
    for side in (1, -1):
        for k, (base_off, ang, L) in enumerate([(0.6, 78, 12.5), (-0.6, 102, 11.5)]):
            b = tuple(thorax + d * base_off)
            tip = polar(b, heading + side * ang, L)
            out.append(make([b, polar(b, heading + side * (ang - 4), L * 0.5), tip], prof_leaf(0.62, 0.45, 0.25, 0.7),
                            "sky", tone="pale", soft=0.25, dip=(k == 0 and side == 1)))
    tail = thorax - d * 15
    out.append(make([tuple(thorax - d * 1.5), tuple(thorax - d * 8), tuple(tail)], prof_line(0.32, 0.18, tail=0.15),
                    "scarlet", tone="dense", dip=True))
    out.append(make([tuple(thorax + d * 1.2), tuple(thorax - d * 1.5)], lambda t: 0.5, "sepia", dip=True))
    head = thorax + d * 2.9
    for side in (1, -1):                                                # 複眼
        e = head + np.array([-d[1], d[0]]) * side * 0.9
        out.append(make([tuple(e), tuple(e + d * 0.3)], lambda t: 0.3, "sepia", dip=False))
    for i in range(1, 6):                                               # 腹節
        p = thorax - d * (2.5 + i * 2.2)
        n = np.array([-d[1], d[0]])
        out.append(make([tuple(p - n * 0.7), tuple(p + n * 0.7)], lambda t: 0.06, "sepia", dip=False))
    for side in (1, -1):                                                # 翅前緣
        for base_off, ang, L in [(0.6, 78, 12.5), (-0.6, 102, 11.5)]:
            b = tuple(thorax + d * base_off)
            out.append(make([b, polar(b, heading + side * (ang - 4), L * 0.5), polar(b, heading + side * ang, L)],
                            prof_line(0.06, 0.02), "sepia", tone="mid", dip=False))
    return tagged(out, "creature")


def cr_butterfly():
    """蝴蝶（俯視，微側）：前翅 3 筆扇開、後翅 2 筆圓收，淡紫群青；
    趁濕在前翅尖點猩紅暈開；墨身、觸角、翅緣小點。"""
    c = (22.0, 74.0)
    axis = -70.0                                  # 身體朝向（頭朝右上）
    out, ink = [], []
    for side in (1, -1):
        for k, (da, L, pk) in enumerate([(62, 12.5, 0.9), (82, 13.0, 1.0), (102, 11.0, 0.95)]):      # 前翅
            a = axis + side * da
            b = polar(c, axis, 1.2)
            out.append(make([b, polar(b, a - side * 5, L * 0.5), polar(b, a, L)], prof_leaf(pk, 0.62, 0.35, 0.5),
                            "violet", tone="pale", soft=0.25, dip=(k == 0)))
        for da, L in [(128, 8.5), (150, 7.5)]:                                                        # 後翅
            a = axis + side * da
            b = polar(c, axis + 180, 0.8)
            out.append(make([b, polar(b, a, L)], prof_leaf(1.0, 0.6, 0.4, 0.45), "violet", tone="pale", soft=0.25))
    for side in (1, -1):
        a = axis + side * 78
        out.append(make([polar(c, a - side * 6, 9.5), polar(c, a + side * 10, 10.5)], lambda t: 0.8, "scarlet",
                        tone="mid", soft=0.9, dip=(side == 1)))
        out.append(make([polar(c, axis + side * 135, 5.5), polar(c, axis + side * 140, 7.0)], lambda t: 0.5,
                        "scarlet", tone="pale", soft=0.7))
    head = polar(c, axis, 2.6)
    ink.append(make([head, polar(c, axis + 180, 5.5)], prof_leaf(0.34, 0.25, 0.25, 0.9), "sepia", dip=True))
    for side in (1, -1):
        tip = polar(head, axis + side * 22, 7.5)
        ink.append(make([head, polar(head, axis + side * 12, 4.0), tip], prof_line(0.06, 0.04), "sepia", dip=False))
        ink.append(make([tip, (tip[0] + 0.2, tip[1] + 0.2)], lambda t: 0.22, "sepia", dip=False))
        for da in (70, 84, 98):
            p = polar(polar(c, axis, 1.2), axis + side * da, 12.0 - abs(da - 84) * 0.06)
            ink.append(make([p, (p[0] + 0.2, p[1] + 0.2)], lambda t: 0.16, "sepia", dip=False))
    return tagged(out + ink, "creature")


def cr_flock():
    """一行歸鳥：遠處小鳥沿斜線排開，近大遠小。"""
    out = []
    for i, (x, y, s) in enumerate([(31, 88, 3.4), (25, 80, 3.0), (30, 74, 2.6), (19, 70, 2.4), (24, 63, 2.0),
                                   (14, 59, 1.8)]):
        (x, y), s = spread((x, y)), grow(s, 3.4)
        for side in (-1, 1):
            out.append(make(quad((x, y), (x + side * s * 0.45, y - s * 0.5), (x + side * s, y - s * 0.1), 10),
                            prof_line(0.22, 0.05), "sepia", dip=(i % 3 == 0 and side == -1)))
    return tagged(out, "creature")


CREATURES = {"A": ("燕子", cr_swallows), "B": ("紅蜻蜓", cr_dragonfly), "C": ("蝴蝶", cr_butterfly),
             "D": ("歸鳥", cr_flock)}
SEALS = {"A": "安", "B": "暖", "C": "野", "D": "遠"}


# ================================================================ 組合
PAINT_ORDER = ["lemon", "scarlet", "sky", "violet", "bronze", "sepia"]
TONE_ORDER = {"faint": 0, "pale": 1, "mid": 2, "dense": 3}


def compose(q1, q2, q3, seed=0):
    """天色整段先畫（保留其內部濕中濕順序）；其餘按顏料分組（淺色在前），同色內淡→濃。"""
    sky = LY.guard(LY.fit_strokes(SKIES[q1][1](), "sky"))
    rest = LY.guard(PLANTS[q2][1](seed) + LY.fit_strokes(CREATURES[q3][1](), "creature"))
    rest = sorted(rest, key=lambda s: (PAINT_ORDER.index(s.paint), TONE_ORDER[s.tone] if s.paint == "sepia" else 0))
    return sky + rest


def render(q, seed=0, path=None, scale=1.0):
    cv = LY.canvas(seed + 1)
    SEAL = LY.get().seal
    seq = compose(q[0], q[1], q[2], seed)
    prev = None
    for st in seq:
        if st.paint != prev:
            st.dip = True
        prev = st.paint
        cv.paint(st)
    cv.seal(SEAL[0], SEAL[1], SEAL[2], SEALS[q[3]])
    if path:
        cv.save(path, scale)
    return cv


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "AAAA"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    cv = render(q, seed, OUT / f"combo_{q}_{seed}.png")
    print(q, seed, len(cv.strokes), "筆")
