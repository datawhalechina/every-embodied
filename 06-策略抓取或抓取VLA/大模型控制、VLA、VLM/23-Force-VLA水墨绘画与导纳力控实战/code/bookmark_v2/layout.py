"""畫幅與版面：書籤實際內芯 54.5 x 173 mm（不含外框）。

座標：mm，原點在內芯左上角，y 向下。
  - 最底部約 15 mm 被畫板夾子夾住；頂部中央有掛繩孔
  - 留白：左右各 PAD_SIDE = 5 mm，上 PAD_TOP = 14 mm，下方畫到離紙邊 PAD_BOTTOM = 15 mm（即夾子上緣）
    → 畫框 box = x 5–49.5, y 14–158（44.5 x 144 mm），所有筆觸（含筆寬）都在框內
  - 版面：天色左上、小生靈左中、地景左下（三者都靠框左），植物沿右側從畫框底長到頂；
    從地上長出的植物、地景器物，墨的最下緣都落在框底
  - 改留白只要改 PAD_* （或呼叫 bookmark(...)），植物映射和各區比例都按畫框自動推算
  - flat=True：真機每種顏色只用原液，不做濕中濕、不做深淺暈染 → 所有筆 tone 一律原液、soft=0，
    本來靠淡染表現的素材改用 elements_flat.py 的線條 / 平塗版本

素材本身仍在原來的「設計座標」（80 x 155 時期）裡寫，渲染時才換到畫幅座標，兩種方式：
  1. 天色 / 小生靈 / 地景 = 小品：整體『等比』縮放平移（fit），形狀不變形；
     比例刻意不按寬度硬縮（0.68），而是 0.82–0.95，讓小舟、燕子這些細節在真筆下還有呼吸空間。
  2. 植物 = 骨架映射：竿、莖、枝的控制點用 P() 橫向收窄、縱向保持全高 → 植物順著書籤變得修長；
     葉、花瓣、松針等細部長度用 D() 只輕微縮小，不會因為收窄而擠成一團。

LEGACY 是舊的 80 x 155 版面（styles.py、hero.py 這些示意稿還在用），P / D / fit 都是恆等。
"""
import math
from contextlib import contextmanager
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Layout:
    name: str
    w: float
    h: float
    bottom: float                 # 最低可落筆 y（畫框下緣）
    right: float                  # 竹葉等葉尖的右界
    hole: tuple = None            # 掛繩孔 (x, y, 保留半徑)；None = 沒有
    clamp: float = 0.0            # 底部夾持高度（預覽畫參考線用）
    box: tuple = None             # 畫框 (x0, y0, x1, y1)：筆觸（含筆寬）不出框；None = 不做邊界守衛（舊版）
    # 植物骨架映射：x' = x_to - (x_from - x) * kx ；y' = y_to + (y - y_from) * ky
    kx: float = 1.0
    x_from: float = 0.0
    x_to: float = 0.0
    ky: float = 1.0
    y_from: float = 0.0
    y_to: float = 0.0
    ds: float = 1.0               # 植物細部縮放
    pk: float = 1.0               # 植物筆壓係數（細部變小，筆也略收）
    spread: float = 1.0           # 小生靈群（燕、歸鳥、魚、螢）在設計座標裡縱向拉開的倍數
    small: float = 1.0            # 群中較小個體與最大個體的尺寸差保留多少（1 = 原樣，0.45 = 差距縮到 45%）
    # 小品等比放置：類別 → (設計錨點, 畫幅錨點, 比例)；個別素材可覆蓋
    fit: dict = field(default_factory=dict)
    fit_over: dict = field(default_factory=dict)
    plant_over: dict = field(default_factory=dict)   # 個別植物的骨架映射覆蓋（kx / x_to / ky ...）與選項（skip）
    seal: tuple = (8.0, 93.0, 5.5)            # 觀眾手蓋印章的建議位置（畫幅座標）
    zones: bool = True                        # 植物是否避讓天色 / 小生靈 / 地景 / 印章區
    flat: bool = False                        # 單一濃度：不暈染、不分深淺（見模組說明）

    # ------------------------------------------------ 植物骨架
    def P(self, p):
        return (self.x_to - (self.x_from - p[0]) * self.kx, self.y_to + (p[1] - self.y_from) * self.ky)

    def D(self, v):
        return v * self.ds

    def plant(self, name):
        """某一種植物用的版面 + 額外選項。plant_over 的鍵：
          kx_mul  橫向收窄倍數再乘這個（>1 = 少收一點）     dx     整株左右平移 mm
          ky_mul  以根部（畫框底）為錨往上拉長的倍數          ds_mul 細部大小再乘這個
          其他鍵（skip、sway、dot …）原樣交給植物函式。"""
        over = dict(self.plant_over.get(name, {}))
        ch = {}
        if "kx_mul" in over:
            ch["kx"] = self.kx * over.pop("kx_mul")
        if "dx" in over:
            ch["x_to"] = self.x_to + over.pop("dx")
        if "ky_mul" in over:
            ch.update(y_from=DESIGN_ROOT_Y, y_to=self.P((0, DESIGN_ROOT_Y))[1], ky=self.ky * over.pop("ky_mul"))
        if "ds_mul" in over:
            ch["ds"] = self.ds * over.pop("ds_mul")
        return (replace(self, **ch) if ch else self), over

    # ------------------------------------------------ 小品
    def fit_of(self, cat, name=None):
        return self.fit_over.get(name) or self.fit.get(cat)

    def fit_pt(self, p, cat, name=None):
        f = self.fit_of(cat, name)
        if not f:
            return p
        (sx, sy), (dx, dy), s = f
        return (dx + (p[0] - sx) * s, dy + (p[1] - sy) * s)

    # ------------------------------------------------ 分區（畫幅座標，給植物避讓用）
    @property
    def sky_zone(self):
        f = self.fit_of("sky")
        s = f[2] if f else 1.0
        return self.fit_pt(DESIGN_SKY_C, "sky"), DESIGN_SKY_R * s

    def rect_zone(self, cat, rect):
        x0, y0 = self.fit_pt(rect[:2], cat)
        x1, y1 = self.fit_pt(rect[2:], cat)
        return (x0, y0, x1, y1)

    @property
    def creature_zone(self):
        cy = DESIGN_CREATURE_CY
        x0, y0, x1, y1 = DESIGN_CREATURE
        y0, y1 = cy + (y0 - cy) * self.spread, cy + (y1 - cy) * self.spread
        return self.rect_zone("creature", (x0, y0, x1, y1))

    @property
    def ground_zone(self):
        return self.rect_zone("ground", DESIGN_GROUND)


# 設計座標（80 x 155 時期）的分區，素材都按這個寫
DESIGN_SKY_C, DESIGN_SKY_R = (22.0, 27.0), 13.0
DESIGN_CREATURE = (7, 48, 36, 90)
DESIGN_CREATURE_CY = 69.0
DESIGN_GROUND = (6, 104, 40, 148)
DESIGN_ROOT_Y = 157.0                      # 植物竿根在設計座標裡的 y
DESIGN_PLANT_X = (-10.0, 78.0)             # 植物骨架映射用的設計 x 範圍 → 框內（骨架偏右，葉可向左伸）
DESIGN_PLANT_Y = (6.0, 157.0)

LEGACY = Layout("80x155", 80.0, 155.0, bottom=156.0, right=74.5)

W, H, CLAMP = 54.5, 173.0, 15.0
PAD_SIDE, PAD_TOP, PAD_BOTTOM = 5.0, 14.0, 15.0     # 留白（mm）：左右、上、下（下 = 離紙邊，15 即夾子上緣）


def bookmark(side=PAD_SIDE, top=PAD_TOP, bottom=PAD_BOTTOM, w=W, h=H, clamp=CLAMP, flat=True):
    """按留白算出畫框，再由畫框推出植物映射、各區比例與位置。"""
    x0, y0, x1, y1 = side, top, w - side, h - bottom
    bw, bh = x1 - x0, y1 - y0
    # 植物骨架：設計 x -10–78 → 框內（竹竿、梅幹落在框的右半，給左邊的小生靈、地景讓位）；設計 y 6–157 → 框頂 + 0.5 到框底
    kx = (bw - 0.5) / (DESIGN_PLANT_X[1] - DESIGN_PLANT_X[0])
    ky = (bh - 0.5) / (DESIGN_PLANT_Y[1] - DESIGN_PLANT_Y[0])
    # 小品比例：跟著框寬，但有上限（不放太大，免得往右壓到植物）
    s_sky = min(0.8, bw / 55.0)
    s_cr = min(0.88, bw / 50.0)
    s_gr = min(0.84, bw / 53.0)
    s_boat, s_lan = min(0.9, bw / 49.0), min(0.82, bw / 54.0)
    # 三者都靠框左：天色以流雲最左端（設計 x=7）、小生靈以區左緣（設計 x=7）、地景以區左緣（設計 x=6）對齊框左
    sky_dst = (x0 + 15.0 * s_sky, y0 + 13.0 * s_sky + 1.0)
    gr_dst = (x0 + 16.0 * s_gr + 0.3, y1 - 0.3)                     # 地景底線（設計 y=148）貼框底
    sky_bottom = sky_dst[1] + 13.0 * s_sky
    gr_top = gr_dst[1] - 44.0 * s_gr
    cr_dst = (x0 + 14.5 * s_cr + 0.3, (sky_bottom + gr_top) / 2 - 3.0)
    return Layout(
        f"{w}x{h} side{side:g} top{top:g} bottom{bottom:g}", w, h,
        bottom=y1, right=x1 - 0.5,
        hole=(w / 2, 6.5, 5.5),                # 掛繩孔：頂部中央（孔心距上緣 6.5 mm，含筆寬餘量的保留半徑 5.5 mm）
        clamp=clamp, box=(x0, y0, x1, y1),
        kx=kx, x_from=DESIGN_PLANT_X[1], x_to=x1 - 0.5,
        ky=ky, y_from=DESIGN_PLANT_Y[0], y_to=y0 + 0.5,
        ds=min(0.86, 0.5 + bw / 100), pk=0.92, flat=flat,
        spread=1.3, small=0.45,
        fit={"sky": (DESIGN_SKY_C, sky_dst, s_sky),
             "creature": ((21.5, DESIGN_CREATURE_CY), cr_dst, s_cr),
             "ground": ((22.0, 148.0), gr_dst, s_gr)},
        fit_over={
            # 小舟：再大一點，船篷竹骨、篙不擠在一起（設計 x 7–39 → 框內）
            "小舟": ((22.0, 148.0), (x0 + 15.0 * s_boat + 0.3, y1 - 0.3), s_boat),
            # 燈籠：竹竿根部（設計 x=8）貼框左，燈籠本身往左讓，不躲在竹竿、蘆葦後面
            "燈籠": ((22.0, 148.0), (x0 + 14.0 * s_lan + 0.9, y1 - 0.3), s_lan),          # 竹竿下端連筆寬留在框內
        },
        plant_over={
            # 以根部為錨往上拉長：花、葉更往上走，少一點上方留白
            "菊": dict(ky_mul=1.15, dx=-1.5),
            "荷": dict(ky_mul=1.2, dx=-2.0, ds_mul=0.7),                # 花舉高到小生靈區之上；荷葉很寬，再小一點才不出框
            "蘭": dict(ky_mul=1.05, kx_mul=1.1, dx=-0.5),
            # 垂掛類：橫向少收一點、少畫一兩串，讓每串之間有空隙
            "柳": dict(kx_mul=1.5, dx=-1.5, skip=(4, 5, 6), sway=0.4),    # sway：柳絲垂得更直，各絲不再匯成一束
            "紫藤": dict(kx_mul=1.6, dx=-0.5, skip=(2, 4), dot=0.85),     # dot：花朵點小一點
        },
        seal=(x0, gr_top - 11.0, 5.5),
    )


BOOKMARK = bookmark()

_cur = BOOKMARK


def get():
    return _cur


@contextmanager
def use(layout):
    global _cur
    saved, _cur = _cur, layout
    try:
        yield layout
    finally:
        _cur = saved


# ================================================================ 筆觸變換
def fit_strokes(strokes, cat, name=None, lay=None):
    """小品：以設計錨點等比縮放到畫幅錨點；筆壓按 0.45 + 0.55 s 適度收細（與 styles.place 一致）。"""
    lay = lay or _cur
    f = lay.fit_of(cat, name)
    if not f:
        return strokes
    s = f[2]
    k = 0.45 + 0.55 * s
    out = []
    for st in strokes:
        out.append(replace(st, pts=[tuple(round(v, 2) for v in lay.fit_pt(p, cat, name)) for p in st.pts],
                           press=[round(min(1.0, p * k), 3) for p in st.press]))
    return out


def press_scale(strokes, lay=None):
    lay = lay or _cur
    if lay.pk == 1.0:
        return strokes
    for st in strokes:
        st.press = [round(min(1.0, p * lay.pk), 3) for p in st.press]
    return strokes


def in_box(p, pad=0.0, lay=None):
    lay = lay or _cur
    if not lay.box:
        return True
    x0, y0, x1, y1 = lay.box
    return x0 + pad <= p[0] <= x1 - pad and y0 + pad <= p[1] <= y1 - pad


def in_hole(p, pad=0.0, lay=None):
    lay = lay or _cur
    return bool(lay.hole) and math.dist(p, lay.hole[:2]) < lay.hole[2] + pad


def guard(strokes, lay=None):
    """最後一道保險：任何超出畫框（留白區、夾子區）或碰到掛繩孔的點都切掉（筆觸在那裡斷開）。
    筆寬一半也算進去，保證墨不會畫進留白。"""
    from painter import brush_width
    lay = lay or _cur
    if not lay.box:
        return strokes

    def ok(p, w):
        r = brush_width(w) / 2
        return in_box(p, r, lay) and not in_hole(p, r, lay)

    out = []
    for st in strokes:
        run_p, run_w = [], []
        for p, w in zip(st.pts, st.press):
            if ok(p, w):
                run_p.append(p); run_w.append(w)
            else:
                if len(run_p) >= 2:
                    out.append(replace(st, pts=run_p, press=run_w))
                    st = replace(st, dip=False)
                run_p, run_w = [], []
        if len(run_p) >= 2:
            out.append(replace(st, pts=run_p, press=run_w))
    return out


def canvas(seed=1, lay=None, guides=True, box=False, clamp=True):
    """按版面建畫布；guides=True 時畫上掛繩孔與夾子區（clamp=False 不畫夾子區，給觀眾看的預覽用），
    box=True 再畫出畫框虛線（都只是預覽，不是機器人軌跡）。"""
    from painter import Canvas
    lay = lay or _cur
    cv = Canvas(lay.w, lay.h, seed=seed)
    if guides:
        if lay is LEGACY or not (lay.hole or lay.clamp):
            cv.frame()
        else:
            cv.guides(lay.hole, lay.clamp if clamp else 0.0, box=lay.box if box else None)
    return cv
