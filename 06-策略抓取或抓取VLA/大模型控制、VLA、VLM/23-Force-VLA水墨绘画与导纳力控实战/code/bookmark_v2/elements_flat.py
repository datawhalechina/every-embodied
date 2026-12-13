"""單一濃度版本（layout.flat = True 時由 catalog 換上）。

真機每種顏色只用原液：不做濕中濕、不做深淺暈染（要暈染就得另備淡色顏料或讓筆蘸水，實機不好控制）。
所以 catalog 會把所有筆的 tone 統一成原液、soft = 0；這裡改寫本來靠淡染表現的素材：
  - 光暈、霞光、月暈、螢光這類大片淡染 → 去掉，或改成細線；
  - 大片淡墨平塗（石面、橋身、亭下土坡、屋前草地）→ 去掉，改用勾線、皴筆、幾筆草；
  - 同色疊色才看得見的細節（燈籠紅骨、荷葉綠脈）→ 改用墨線；
  - 油紙傘重新設計：俯看的整把傘，紅色傘面一格一格平塗，格與格之間留紙白當傘骨。
座標同設計座標（80 x 155 時期，見 elements.py）。沒列在 FLAT 裡的素材本來就是線條或平塗，照用原版。
"""
import math

import numpy as np

import elements as E
import elements_more as M
from elements import SKY_C, spread, tagged
from elements_more import dab, dot, ellipse, fill_poly, line
from painter import cubic, make, polar, prof_leaf, prof_line, quad


def _no_fill(strokes, paints=None):
    """去掉 fill_poly 產生的大片平塗（fill_poly 的筆 reach = 400、soft ≥ 0.5）。"""
    return [s for s in strokes if not (s.reach == 400 and s.soft >= 0.5 and (paints is None or s.paint in paints))]


def inset_poly(poly, d):
    """閉合多邊形向內縮 d mm（斜接；對這裡用到的圓滑形狀夠用）。"""
    P = np.asarray(poly, float)
    if np.allclose(P[0], P[-1]):
        P = P[:-1]
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    sgn = 1.0 if area > 0 else -1.0
    out = []
    n = len(P)
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        n1 = np.array([-(b - a)[1], (b - a)[0]]) / (np.linalg.norm(b - a) + 1e-9) * sgn
        n2 = np.array([-(c - b)[1], (c - b)[0]]) / (np.linalg.norm(c - b) + 1e-9) * sgn
        m = n1 + n2
        k = 1.0 + float(np.dot(n1, n2))
        out.append(tuple(b + d * m / max(k, 0.3)))
    return out


def _solid(poly, paint, angle=0.0, spacing=1.6, dip=True):
    """平塗一塊顏色、邊緣乾淨：先在內縮的形狀裡來回平塗，再沿邊走一圈同色細筆把輪廓收圓。
    （直接平塗時每行兩頭的筆肚會凸出邊界，邊緣成鋸齒。）"""
    out = fill_poly(inset_poly(poly, 1.1), angle, spacing, 0.4, paint, "dense", 0.0, inset=0.6, rows_per_dip=99)  # 一筆來回塗完，不留接縫
    edge = inset_poly(poly, 0.6)
    out.append(make(edge + edge[:2], lambda t: 0.19, paint, dip=False, reach=400))
    if out:
        out[0].dip = dip
    return out


def _disk(c, r, paint):
    """平塗圓面。"""
    return _solid(ellipse(c, r, r, 0, 360, 0, 48)[:-1], paint)


# ================================================================ 天色
def sky_sunset():
    """夕陽：一輪平塗紅日，下面兩道細細的霞線。"""
    c, r = SKY_C, 7.2
    out = _disk(c, r, "scarlet")
    for dy, L, pk in [(r + 2.6, 22, 0.16), (r + 5.0, 13, 0.12)]:
        p0, p1 = (c[0] - L / 2, c[1] + dy), (c[0] + L / 2, c[1] + dy - 0.6)
        out.append(make(quad(p0, (c[0], p0[1] + 0.5), p1), prof_leaf(pk, 0.45, 0.03, 0.9), "scarlet", dip=False))
    return tagged(out, "sky")


def sky_moon():
    """明月：檸檬黃平塗滿月，一縷紫群青薄雲橫過下緣。"""
    c, r = SKY_C, 7.0
    out = _disk(c, r, "lemon")
    out.append(make(quad((c[0] - 12, c[1] + r + 2.2), (c[0] - 2, c[1] + r + 0.8), (c[0] + 9, c[1] + r + 2.0)),
                    prof_leaf(0.2, 0.4, 0.03, 1.0), "violet"))
    out.append(make(quad((c[0] - 5, c[1] + r + 4.6), (c[0] + 3, c[1] + r + 3.6), (c[0] + 12, c[1] + r + 4.8)),
                    prof_leaf(0.14, 0.4, 0.03, 1.0), "violet", dip=False))
    return tagged(out, "sky")


def sky_clouds():
    """流雲：三道兩頭尖的天藍青細長筆，雲頭各捲一個小卷（祥雲）。"""
    c = SKY_C
    out = []
    for k, (dx, dy, L, pk) in enumerate([(-2, -5, 24, 0.3), (4, 1, 28, 0.34), (-4, 7, 18, 0.24)]):
        p0 = (c[0] + dx - L / 2, c[1] + dy)
        p1 = (c[0] + dx + L / 2, c[1] + dy - 0.8)
        out.append(make(quad(p0, ((p0[0] + p1[0]) / 2, p0[1] - 1.4), p1, 20), prof_leaf(pk, 0.3, 0.03, 1.4), "sky",
                        dip=True))
        rc = 1.5 + 0.2 * k
        cc = (p0[0] + rc, p0[1])
        out.append(make([polar(cc, a, rc * (1 - 0.25 * (a - 180) / 250)) for a in range(180, 431, 25)],
                        lambda t: 0.08, "sky", dip=False))
    return tagged(out, "sky")


def sky_dawn():
    """朝霞：小小的檸檬黃初日 + 兩道細猩紅霞線。"""
    c = SKY_C
    out = _disk((c[0] + 2, c[1] - 3), 4.2, "lemon")
    for dy, L, pk in [(3.5, 24, 0.22), (7.0, 16, 0.15)]:
        p0, p1 = (c[0] - L / 2 - 2, c[1] + dy), (c[0] + L / 2 + 2, c[1] + dy - 1.5)
        out.append(make(quad(p0, ((p0[0] + p1[0]) / 2, p0[1] + 0.8), p1), prof_leaf(pk, 0.4, 0.03, 0.9), "scarlet",
                        dip=True))
    return tagged(out, "sky")


def sky_crescent():
    """新月：只留檸檬黃月牙，不畫外圈紫暈。"""
    return tagged([s for s in M.sky_crescent() if s.paint != "violet"], "sky")


def sky_stars():
    """星斗：去掉每顆星的柔光，星點稍大一點。"""
    out = []
    for s in M.sky_stars():
        if s.paint == "lemon" and s.soft >= 1.0:
            continue
        if s.paint == "lemon" and len(set(s.press)) == 1 and s.press[0] >= 0.3:
            s.press = [0.42] * len(s.press)
        out.append(s)
    return tagged(out, "sky")


def sky_rain():
    """細雨：雲改成一條紫群青細線勾的雲（上緣幾個圓拱），雨絲照舊。"""
    c = SKY_C
    pts = []
    for k, (cx, r) in enumerate([(-9.5, 3.0), (-3.5, 4.0), (3.0, 3.4), (8.8, 2.6)]):
        pts += [polar((c[0] + cx, c[1] - 8.5), a, r) for a in range(180, 361, 20)][(1 if k else 0):]
    out = [make(pts, prof_line(0.1, 0.07), "violet", dip=True),
           make([(c[0] - 12.5, c[1] - 8.4), (c[0] + 11.4, c[1] - 8.6)], prof_leaf(0.12, 0.5, 0.03, 0.8), "violet",
                dip=False)]
    out += [s for s in M.sky_rain() if s.paint == "sky"]
    return tagged(out, "sky")


def sky_rainbow():
    """虹：三道同心弧，紅黃藍各一筆，弧寬略窄於間距，彼此不疊。"""
    c = (SKY_C[0] + 2, SKY_C[1] + 16)
    out = []
    for r, paint in [(17.0, "scarlet"), (14.6, "lemon"), (12.2, "sky")]:
        arc = [polar(c, a, r) for a in range(198, 343, 5)]
        out.append(make(arc, prof_leaf(0.4, 0.5, 0.04, 0.8), paint, dip=True))
    return tagged(out, "sky")


# ================================================================ 小生靈
def cr_butterfly():
    """蝴蝶：前翅紫群青、後翅猩紅（兩色分開，不靠疊色），墨身、觸角、翅緣小點。"""
    c, axis = (22.0, 74.0), -70.0
    out, ink = [], []
    for side in (1, -1):
        for k, (da, L, pk) in enumerate([(62, 12.5, 0.9), (82, 13.0, 1.0), (102, 11.0, 0.95)]):
            a = axis + side * da
            b = polar(c, axis, 1.2)
            out.append(make([b, polar(b, a - side * 5, L * 0.5), polar(b, a, L)], prof_leaf(pk * 0.75, 0.62, 0.3, 0.5),
                            "violet", dip=(k == 0)))
        for k, (da, L) in enumerate([(128, 8.5), (150, 7.5)]):
            a = axis + side * da
            b = polar(c, axis + 180, 0.8)
            out.append(make([b, polar(b, a, L)], prof_leaf(0.75, 0.6, 0.3, 0.45), "scarlet", dip=(k == 0)))
    head = polar(c, axis, 2.6)
    ink.append(make([head, polar(c, axis + 180, 5.5)], prof_leaf(0.34, 0.25, 0.25, 0.9), "sepia", dip=True))
    for side in (1, -1):
        tip = polar(head, axis + side * 22, 7.5)
        ink.append(make([head, polar(head, axis + side * 12, 4.0), tip], prof_line(0.06, 0.04), "sepia", dip=False))
        ink.append(dot(tip, 0.22, dip=False))
        for da in (70, 84, 98):
            ink.append(dot(polar(polar(c, axis, 1.2), axis + side * da, 12.0 - abs(da - 84) * 0.06), 0.16, dip=False))
    return tagged(out + ink, "creature")


def cr_firefly():
    """螢火：不畫柔光，每隻一小點檸檬黃（亮的尾巴）+ 墨色小身子。"""
    pts = [spread(p) for p in [(12, 84), (17, 76), (14, 66), (22, 61), (29, 70), (26, 54), (33, 50)]]
    out = []
    for k, p in enumerate(pts):
        out.append(dab(p, -60 + k * 23, 2.0, 0.34, "lemon", dip=(k == 0)))
    for k, p in enumerate(pts):
        out.append(dab(polar(p, -60 + k * 23, 1.3), -60 + k * 23, 1.4, 0.18, "sepia", dip=(k == 0)))
    return tagged(out, "creature")


# ================================================================ 地景 / 器物
def _grass(base, n=3, h=4.0, spread_=1.6, seed=0):
    out = []
    for i in range(n):
        a = -90 + (i - (n - 1) / 2) * 22
        b = (base[0] + (i - (n - 1) / 2) * spread_ * 0.4, base[1])
        out.append(make(quad(b, polar(b, a + 8, h * 0.5), polar(b, a, h * (0.8 + 0.2 * ((i + seed) % 2)))),
                        prof_line(0.14, 0.0, 0.6), "bronze", dip=(i == 0)))
    return out


def g_rock():
    """石：去掉兩大片淡墨平塗，暗面改用幾筆乾筆皴；輪廓、結構線、苔點、小草照舊。"""
    out = _no_fill(M.g_rock())
    for x, y, L in [(10.5, 140.5, 3.6), (13.5, 138, 3.2), (16.5, 135.5, 3.0), (15, 141.5, 2.6)]:
        out.append(make([(x, y), (x - 1.0, y + L)], prof_leaf(0.2, 0.3, 0.1), "sepia", reach=10, load=0.55, dip=False))
    return tagged(out, "ground")


def _silhouette(poly, dip=False):
    """小人物的身子：墨色剪影（窄的平塗 + 一圈細邊）。"""
    out = fill_poly(poly, 90, 1.0, 0.22, "sepia", "dense", 0.0, inset=0.15, rows_per_dip=99)
    out.append(make(list(poly) + [poly[0]], lambda t: 0.06, "sepia", dip=False))
    if out:
        out[0].dip = dip
    return out


def g_pavilion():
    """小亭：亭中一人靜靜坐著（簡筆剪影）。去掉亭下的淡綠土坡平塗，台基下一條地線 + 幾叢草；深色瓦頂照舊平塗。"""
    out = _no_fill(M.g_pavilion(), paints=("bronze",))
    out += _silhouette([(21.4, 127.6), (22.6, 127.6), (24.5, 133.7), (19.5, 133.7)])
    out.append(dot((22.0, 126.5), 0.3, dip=False))                                       # 頭
    out.append(make([(6.5, 138.6), (37.5, 138.6)], prof_leaf(0.1, 0.5, 0.02, 0.8), "sepia", dip=False))
    for b in [(8.5, 138.3), (36, 138.3)]:
        out += _grass(b, 3, 3.2)
    return tagged(out, "ground")


def g_bridge():
    """小橋：去掉橋身淡墨平塗，只留勾線、欄杆和水紋；橋頂一個人正走過，肩上挑著一個小包袱（簡筆剪影）。"""
    out = _no_fill(M.g_bridge())
    out += _silhouette([(18.9, 114.9), (19.6, 114.9), (20.8, 119.6), (17.5, 119.6)])
    out.append(dot((19.25, 113.8), 0.28, dip=False))                                     # 頭
    out.append(make([(18.3, 119.5), (17.6, 120.3)], prof_line(0.06, 0.05), "sepia", dip=False))   # 腳
    out.append(make([(20.0, 119.5), (20.8, 120.3)], prof_line(0.06, 0.05), "sepia", dip=False))
    out.append(make([(18.6, 115.3), (22.4, 114.3)], prof_line(0.06, 0.05), "sepia", dip=False))   # 扛在肩後的竹杖
    out.append(make([(22.3, 114.4), (22.5, 116.0)], prof_leaf(0.3, 0.5, 0.2, 0.8), "sepia", dip=False))  # 包袱
    return tagged(out, "ground")


def g_boat():
    """小舟：一葉漁舟。船尾坐著一位戴斗笠、披簑衣的漁人，一竿細線垂進水裡（原來的長篙不畫）。"""
    out = [s for s in M.g_boat() if tuple(s.pts[0]) != (33.5, 131.0)]
    out += _silhouette([(30.6, 125.6), (32.0, 125.6), (33.9, 131.2), (28.9, 131.2)])      # 簑衣
    out.append(dot((31.3, 124.9), 0.28, dip=False))                                      # 頭
    out.append(make([(28.6, 124.5), (31.3, 122.3), (34.0, 124.5)], prof_line(0.16, 0.16), "sepia", dip=False))  # 斗笠
    out.append(make([(28.2, 124.6), (34.4, 124.6)], prof_line(0.12, 0.12), "sepia", dip=False))
    out.append(make([(33.2, 127.6), (39.3, 117.2)], prof_line(0.07, 0.02), "sepia", dip=False))                 # 釣竿
    out.append(make([(39.3, 117.2), (39.6, 139.4)], prof_line(0.02, 0.02), "sepia", dip=False))                 # 釣線
    return tagged(out, "ground")


def g_ripples():
    """漣漪：一面湖，一圈一圈的水紋；遠處兩重淡淡的山（紫群青細線勾山脊，兩頭收尖，不暈染）。"""
    far = cubic((5.5, 121.5), (13, 109.5), (22, 117.5), (27, 111.5), 24)
    far += cubic(far[-1], (31, 108.5), (35, 118.5), (39.5, 120.5), 16)[1:]
    back = cubic((14.5, 116.8), (18.5, 111.0), (21.5, 110.5), (24.5, 113.0), 14)         # 後一重小山，從主山脊後面探出
    out = [make(far, prof_leaf(0.12, 0.45, 0.03, 0.9), "violet", dip=True),
           make(back, prof_leaf(0.08, 0.5, 0.03, 0.9), "violet", dip=False)]
    rings = [st for st in M.g_ripples()                  # 最內一圈會疊在紅色落花上（藍疊紅近乎黑），不畫
             if not (st.paint == "sky" and max(x for x, _ in st.pts) - min(x for x, _ in st.pts) < 8)]
    return tagged(out + rings, "ground")


def g_hut():
    """茅屋：去掉屋前淡綠草地平塗，改成一條地線 + 幾叢草；檸檬黃草頂、深色門窗照舊。"""
    out = _no_fill(M.g_hut(), paints=("bronze",))
    out.append(make([(6, 146.8), (39, 146.8)], prof_leaf(0.1, 0.5, 0.02, 0.8), "sepia", dip=False))
    for b in [(8, 146.5), (14.5, 146.5), (30, 146.5), (37, 146.5)]:
        out += _grass(b, 3, 3.2)
    return tagged(out, "ground")


def g_lantern():
    """燈籠：紅色燈身平塗（只用一種紅），乾後用墨畫三道細骨、上下蓋、提桿和穗。
    原版的『濃紅骨畫在淡紅身上』要兩種濃度，這裡改成墨骨。"""
    lc = (31.5, 126)
    out = _solid(ellipse(lc, 6.2, 7.5, 0, 360, 0, 40)[:-1], "scarlet", angle=90)
    out += [s for s in M.g_lantern() if s.paint == "sepia"]                           # 提桿、上下蓋、穗
    for dx in (-3.4, 0, 3.4):
        rib = [(lc[0] + dx * math.cos(math.radians(a)), lc[1] + 7.0 * math.sin(math.radians(a))) for a in range(-80, 81, 10)]
        out.append(make(rib, prof_line(0.035, 0.035), "sepia", dip=False))
    return tagged(out, "ground")


def g_umbrella():
    """油紙傘（重新設計）：側看一把撐開、略向左傾的傘。
    傘面一整塊紅色平塗（邊緣用同色細筆收齊），乾後用墨畫：細傘骨、下緣一彎一彎的傘邊、傘頂、傘柄。"""
    O, R = (23.0, 128.5), -12.0
    cr, sr = math.cos(math.radians(R)), math.sin(math.radians(R))
    T = lambda p: (O[0] + p[0] * cr - p[1] * sr, O[1] + p[0] * sr + p[1] * cr)
    TT = lambda pts: [T(p) for p in pts]
    W2, Hh = 14.0, 9.6
    apex = (0.0, -Hh)
    th = np.linspace(-90, 90, 6)                                   # 6 根看得見的傘骨（兩側透視壓縮）
    rim = [(W2 * math.sin(math.radians(t)), 1.4 * math.cos(math.radians(t))) for t in th]
    left = cubic(rim[0], (-W2 + 0.4, -5.2), (-6.8, -Hh), apex, 18)
    right = cubic(apex, (6.8, -Hh), (W2 - 0.4, -5.2), rim[-1], 18)
    scallops = []
    for a, b in zip(rim, rim[1:]):                                 # 傘緣：兩骨之間向上微凹
        scallops.append(quad(a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 1.1), b, 8))
    bottom = [p for sc in scallops[::-1] for p in sc[::-1][1:]]
    canopy = left + right[1:] + bottom[1:-1]
    out = _solid(TT(canopy), "scarlet", angle=R)
    ink = []
    for k, q in enumerate(rim[1:-1]):                              # 傘骨
        ctrl = (q[0] * 0.62, -Hh * 0.62 + q[1] * 0.4)
        ink.append(make(TT(quad(apex, ctrl, q, 14)), prof_line(0.05, 0.035), "sepia", dip=(k == 0)))
    for sc in scallops:
        ink.append(make(TT(sc), prof_line(0.08, 0.08), "sepia", dip=False))
    ink.append(make(TT(left), prof_line(0.06, 0.04), "sepia", dip=False))
    ink.append(make(TT(right), prof_line(0.04, 0.06), "sepia", dip=False))
    ink.append(make(TT([apex, (0, -Hh - 2.0)]), prof_line(0.16, 0.08), "sepia", dip=False))       # 傘頂
    ink.append(make(TT([(0, 1.6), (0, 15.0)]), prof_line(0.12, 0.1), "sepia", dip=False))          # 傘柄
    ink.append(make(TT(quad((0, 15.0), (0.2, 17.6), (2.7, 17.2), 10)), prof_line(0.12, 0.08), "sepia", dip=False))
    ink.append(make([(9, 147.6), (37, 147.6)], prof_leaf(0.1, 0.5, 0.02, 0.8), "sepia", dip=False))  # 地線
    for b in [(12, 147.3), (33, 147.3)]:
        ink += _grass(b, 3, 3.0)
    return tagged(out + ink, "ground")


FLAT = {"夕陽": sky_sunset, "明月": sky_moon, "流雲": sky_clouds, "朝霞": sky_dawn, "新月": sky_crescent,
        "星斗": sky_stars, "細雨": sky_rain, "虹": sky_rainbow,
        "蝴蝶": cr_butterfly, "螢火": cr_firefly,
        "石": g_rock, "小亭": g_pavilion, "小橋": g_bridge, "茅屋": g_hut, "燈籠": g_lantern, "油紙傘": g_umbrella,
        "小舟": g_boat, "漣漪": g_ripples}
