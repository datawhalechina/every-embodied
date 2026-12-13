"""主畫 v1：「清風」— 夕陽、竹、雙燕。先把一張畫好，再拆成素材。

（舊版 80 x 155 mm 原型；現行畫幅見 layout.py。）畫面順序（也就是機器人換筆順序）：
  猩紅（夕陽、燕喉）→ 檸檬黃（夕陽暖光）→ 青銅綠（地面草）→ 烏賊墨（竹、燕、題字）
"""
import math
import sys
from pathlib import Path

import numpy as np

import layout as LY
from painter import Canvas, Stroke, make, cubic, quad, polar, chaikin, glyph, \
    prof_leaf, prof_bone, prof_line

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(11)


def jit(a=1.0):
    return float(rng.uniform(-a, a))


# ---------------------------------------------------------------- 元件
def sun(c, r, tag="sun"):
    """夕陽：淡猩紅濕畫圓 + 下緣檸檬黃濕中濕。"""
    out = []
    # 先沿圓周走一圈（定邊），再在圓內來回填，筆肚壓滿
    ring = [polar(c, a, r - 1.6) for a in range(200, 200 + 361, 12)]
    out.append(make(ring, lambda t: 0.75, "scarlet", tone="faint", soft=0.9, reach=200, tag=tag))
    for i, dy in enumerate(np.arange(-r + 2.4, r - 1.4, 1.8)):
        dx = math.sqrt(max(0.0, (r - 2.4) ** 2 - dy ** 2))
        pts = [(c[0] - dx, c[1] + dy), (c[0], c[1] + dy + 0.4), (c[0] + dx, c[1] + dy)]
        if i % 2:
            pts = pts[::-1]
        out.append(make(pts, lambda t: 0.85, "scarlet", tone="faint", soft=1.1, reach=200, dip=False, tag=tag))
    return out


def sun_glow(c, r, tag="sun"):
    out = []
    for dy in (r * 0.2, r * 0.42, r * 0.62):
        dx = math.sqrt(max(0.0, (r - 2.6) ** 2 - dy ** 2))
        out.append(make([(c[0] - dx, c[1] + dy), (c[0] + dx, c[1] + dy - 0.3)], lambda t: 0.75,
                        "lemon", tone="pale", soft=0.8, reach=200, tag=tag))
    return out


def leaf(base, ang, L, peak=0.58, curve=-0.10, tone="dense", tag="bamboo", dip=False, paint="sepia"):
    tip = polar(base, ang, L)
    mid = polar(((base[0] + tip[0]) / 2, (base[1] + tip[1]) / 2), ang + 90, curve * L)
    return make(quad(base, mid, tip, 20), prof_leaf(peak, 0.2 + jit(0.04), 0.06, 1.25), paint,
                tone=tone, dip=dip, reach=60, tag=tag)


WIND = 22.0   # 風向：葉尖平均朝右下 22°


def wind_branch(origin, ang, L, tone="dense", tag="bamboo", leaves=(0.55, 0.85, 1.0), n_leaf=(2, 3, 3),
                size=1.0, p0=0.22, back=False, paint="sepia"):
    """一根被風吹向右的小枝 + 沿枝分佈的竹葉。回傳 (枝筆, 葉筆)。"""
    o = np.array(origin, float)
    pts = [tuple(o)]
    a = ang
    seg = L / 3
    for i in range(3):
        a += 9 + jit(4)                       # 越往外越被風壓低
        o = np.array(polar(tuple(o), a, seg))
        pts.append(tuple(o))
    br = [make(pts, prof_line(p0, 0.06), paint, tone=tone if back else "dense", dip=False, reach=80, tag=tag)]
    lv = []
    path = np.array(chaikin(pts, 2))
    for f, k in zip(leaves, n_leaf):
        base = tuple(path[min(len(path) - 1, int(f * (len(path) - 1)))])
        fan_c = WIND + 14 + jit(14) + (10 if f < 0.7 else 0)      # 這一簇的中心方向
        spread = 21 + jit(5)
        for j in range(k):
            la = fan_c + (j - (k - 1) / 2) * spread + jit(5)
            main = j == (k - 1) // 2
            Ln = (16.5 + jit(3.0)) * size * (1.0 if main else 0.78 + jit(0.1))
            tip = polar(base, la, Ln)
            xr = LY.get().right
            if tip[0] > xr:                   # 別出框
                Ln *= max(0.45, (xr - base[0]) / max(1e-3, tip[0] - base[0]))
            lv.append(leaf(base, la, Ln, 0.46 + jit(0.05), -0.09 + jit(0.05), tone, tag, dip=(len(lv) % 4 == 0), paint=paint))
    return br, lv


def cluster(base, spec, tone="dense", tag="bamboo", size=1.0):
    """spec: [(角度, 長度, 彎曲), ...]，從同一點發出（個字 / 介字 / 分字）。"""
    out = []
    for i, (a, L, cv) in enumerate(spec):
        b = polar(base, a, 0.8)
        out.append(leaf(b, a + jit(3), L * size, 0.62 + jit(0.06), cv, tone, tag, dip=(i == 0)))
    return out


def stalk(p0, p1, p2, p3, cuts, w0, w1, tone="dense", tag="bamboo", paint="sepia"):
    """竹竿：按節分段，每節一筆；節間留 0.9mm 空隙，再補『節』。"""
    curve = np.array(cubic(p0, p1, p2, p3, 400))
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
    at = lambda t: curve[min(len(curve) - 1, int(np.searchsorted(s, t)))]
    strokes, nodes = [], []
    total = seg.sum()
    gap = 0.75 / total
    for a, b in zip(cuts, cuts[1:]):
        lo, hi = a + (gap if a > 0 else 0), b - (gap if b < 1 else 0)
        pts = [tuple(at(lo + (hi - lo) * k / 16)) for k in range(17)]
        p = w0 + (w1 - w0) * (a + b) / 2
        prof = prof_bone(p, 0.22) if b < 1 else (lambda t, p=p: p * (1 - 0.85 * t ** 2))
        strokes.append(make(pts, prof, paint, tone=tone, dip=True, reach=26, load=1.0, tag=tag, solid=True))
        if b < 1:
            nodes.append((at(b), at(b + 0.01) - at(b - 0.01), p))
    for (pt, d, p) in nodes:
        d = d / (np.linalg.norm(d) + 1e-9)
        n = np.array([-d[1], d[0]])
        hw = (0.35 + 4.4 * p) / 2 + 0.15
        pts = [tuple(pt - n * hw + d * 0.25), tuple(pt - n * hw * 0.3 - d * 0.2), tuple(pt + n * hw * 0.5 - d * 0.1),
               tuple(pt + n * hw + d * 0.3)]
        strokes.append(make(pts, prof_line(0.13, 0.07), paint, tone={"pale": "mid", "faint": "pale"}.get(tone, "dense"),
                            dip=False, tag=tag, solid=True))
    return strokes, at


def branch(pts, p0=0.24, p1=0.08, tag="bamboo"):
    return make(pts, prof_line(p0, p1), "sepia", tone="dense", dip=False, reach=80, tag=tag)


def swallow(head, heading, s=1.0, tag="swallow"):
    """燕：頭身一筆、兩翼各一筆（後掠）、剪刀尾兩筆。heading 為飛行方向角度。"""
    d = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
    H = np.array(head)
    tail = H - d * 5.2 * s
    shoulder = H - d * 1.7 * s
    out = [make([tuple(H), tuple(H - d * 2.6 * s), tuple(tail)], prof_leaf(0.42, 0.22, 0.25, 1.2), "sepia",
                tag=tag, reach=40)]
    for side in (1, -1):
        tipdir = heading + side * 128
        tip = polar(tuple(shoulder), tipdir, 8.5 * s)
        mid = polar(tuple(shoulder), heading + side * 100, 4.6 * s)
        out.append(make([tuple(shoulder), mid, tip], prof_leaf(0.36, 0.18, 0.2, 1.6), "sepia", dip=False, tag=tag))
        out.append(make([tuple(tail), polar(tuple(tail), heading + 180 + side * 16, 3.6 * s)],
                        prof_line(0.12, 0.02), "sepia", dip=False, tag=tag))
    return out


def swallow_throat(head, heading, s=1.0, tag="swallow"):
    d = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
    p = np.array(head) - d * 0.9 * s
    return [make([tuple(p + d * 0.3), tuple(p - d * 0.3)], lambda t: 0.16, "scarlet", tone="dense", tag=tag)]


def grass(base, ang, L, curve, tone="mid", tag="ground"):
    tip = polar(base, ang, L)
    mid = polar(((base[0] + tip[0]) / 2, (base[1] + tip[1]) / 2), ang + 90, curve * L)
    return make(quad(base, mid, tip, 16), prof_line(0.2, 0.0, tail=0.7), "bronze", tone=tone, tag=tag)


# ---------------------------------------------------------------- 構圖
def compose():
    S = []
    SUN_C, SUN_R = (58.5, 25.5), 8.8
    SW1, SW2 = ((22.0, 70.0), 205), ((13.5, 82.0), 210)     # 燕子逆風往左上飛

    # 1. 猩紅：夕陽 + 燕喉
    S += sun(SUN_C, SUN_R)
    S += swallow_throat(*SW1, 1.0) + swallow_throat(*SW2, 0.8)
    # 2. 檸檬黃：夕陽下緣暖光（濕中濕，趁猩紅未乾）
    S += sun_glow(SUN_C, SUN_R)
    # 3. 青銅綠：左下遠竹（最遠一層，用綠拉開空間）
    sc, at_c = stalk((17, 156), (16.5, 138), (19, 118), (21, 104), [0, .22, .45, .66, .85, 1], 0.36, 0.26,
                     tone="pale", tag="bamboo_far", paint="bronze")
    S += sc
    for t, ang, L in [(1.0, -60, 6), (.85, -30, 8), (.45, -15, 7)]:
        br, lv = wind_branch(tuple(at_c(t)), ang, L, tone="pale", tag="bamboo_far", size=0.8,
                             leaves=(0.6, 1.0), n_leaf=(2, 3), back=True, paint="bronze")
        S += br + lv

    # 4. 烏賊墨
    # 4a 遠竹（中墨）與遠葉（淡墨）先畫，近竹壓在上面
    sb, at_b = stalk((66, 156), (66.5, 130), (63, 108), (62, 84), [0, .18, .36, .53, .69, .85, .95], 0.46, 0.32,
                     tone="mid", tag="bamboo_back")
    S += sb
    back_leaves = []
    for t, ang, L in [(.85, -40, 9), (.53, -30, 8)]:
        br, lv = wind_branch(tuple(at_b(t)), ang, L, tone="pale", tag="bamboo_back", size=0.85,
                             leaves=(0.6, 1.0), n_leaf=(2, 3), back=True)
        S += br; back_leaves += lv
    for o, ang, L in [((44, 58), -35, 12), ((40, 100), -20, 10), ((50, 40), -50, 9)]:
        br, lv = wind_branch(o, ang, L, tone="pale", tag="bamboo_back", size=0.9, leaves=(0.5, 1.0),
                             n_leaf=(2, 3), back=True)
        S += br; back_leaves += lv
    for t, ang, L in [(.95, -55, 7)]:
        br, lv = wind_branch(tuple(at_b(t)), ang, L, tone="pale", tag="bamboo_back", size=0.85,
                             leaves=(0.6, 1.0), n_leaf=(2, 3), back=True)
        S += br; back_leaves += lv
    S += back_leaves

    # 4b 近竹竿：從右下入畫，向左上挺，竹梢被風壓向右
    sa, at_a = stalk((50, 157), (53, 118), (38, 74), (37.5, 16),
                     [0, .1, .21, .32, .43, .53, .62, .71, .79, .86, .92, .96, 1], 0.72, 0.30)
    S += sa
    # 4c 枝與濃葉：主要向右；高處葉密，低處稀
    front = []
    for t, ang, L, lv_spec, size in [
        (.96, -55, 8, ((0.6, 1.0), (2, 3)), 0.8),
        (.92, -40, 13, ((0.45, 0.8, 1.0), (2, 2, 3)), 0.95),
        (.86, -25, 17, ((0.4, 0.7, 1.0), (2, 3, 3)), 1.0),
        (.79, -15, 16, ((0.5, 0.8, 1.0), (2, 2, 3)), 1.0),
        (.71, -10, 13, ((0.6, 1.0), (2, 3)), 0.95),
        (.62, 0, 10, ((0.7, 1.0), (2, 2)), 0.9),
        (.43, 5, 12, ((0.6, 1.0), (2, 3)), 0.95),
    ]:
        br, lv = wind_branch(tuple(at_a(t)), ang, L, leaves=lv_spec[0], n_leaf=lv_spec[1], size=size)
        S += br; front += lv
    # 左側兩小枝：枝向左，但葉仍被吹向右，壓過竹竿 → 有風的動勢
    for t, ang, L in [(.75, -150, 7), (.53, -160, 6)]:
        o = tuple(at_a(t))
        tip = polar(o, ang, L)
        S.append(branch([o, polar(o, ang + 8, L * 0.5), tip], 0.2, 0.06))
        for j in range(3):
            front.append(leaf(tip, WIND + 10 + (j - 1) * 20 + jit(6), 14 + jit(2), 0.55, -0.1, dip=(j == 0)))
    S += front
    # 竹梢嫩葉
    S += [leaf((37.6, 16.5), -70 + jit(5), 8, 0.42, -0.12, dip=True), leaf((37.6, 16.5), -40, 9, 0.42, -0.1)]

    # 4d 燕
    S += swallow(*SW1, 1.0) + swallow(*SW2, 0.8)
    # 4e 題字（豎排，左上）
    S += glyph("清", 8.6, 21.0, 12.0, weight=0.72)
    S += glyph("風", 8.6, 34.0, 12.0, weight=0.72)
    return S


def main(name="hero_v1"):
    """舊的 80 x 155 主畫原型，按舊版面渲染。"""
    cv = Canvas(80, 155)
    cv.frame()
    with LY.use(LY.LEGACY):
        seq = compose()
    for st in seq:
        cv.paint(st)
    cv.seal(11.6, 48.5, 6.0, "畫")
    cv.save(OUT / f"{name}.png")
    cv.save(OUT / f"{name}_small.png", 0.5)
    cv.export(OUT / f"{name}_strokes.json")
    by = {}
    for s in cv.strokes:
        by[s.paint] = by.get(s.paint, 0) + 1
    print(len(cv.strokes), "筆", by)


if __name__ == "__main__":
    main(*sys.argv[1:])
