"""素材目錄：按名稱登記全部素材；組合、渲染、導出。

畫幅：書籤內芯 54.5 x 173 mm（layout.BOOKMARK）。element() 回傳的筆觸已經是畫幅座標，
並且已經過 layout.guard()：不會落在紙外、掛繩孔、底部夾子區。

  python3 catalog.py sheets      # 每類素材單獨成圖：out/catalog_*.png
  python3 catalog.py export      # 導出全部素材的筆觸 JSON：out/assets/<類>/<名>.json（植物各 5 個種子）
  python3 catalog.py one 夕陽 竹 燕子 小舟 3   # 渲染一張組合（最後是種子）
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

import elements as E
import elements_flat as F
import elements_more as M
import layout as LY

OUT = Path(__file__).parent / "out"

SKY = {"夕陽": E.sky_sunset, "明月": E.sky_moon, "流雲": E.sky_clouds, "朝霞": E.sky_dawn,
       "新月": M.sky_crescent, "星斗": M.sky_stars, "細雨": M.sky_rain, "虹": M.sky_rainbow}
PLANT = {"竹": E.plant_bamboo, "蘭": E.plant_orchid, "梅": E.plant_plum, "蘆葦": E.plant_reed,
         "柳": M.plant_willow, "松": M.plant_pine, "荷": M.plant_lotus, "紫藤": M.plant_wisteria, "菊": M.plant_chrys}
CREATURE = {"燕子": E.cr_swallows, "紅蜻蜓": E.cr_dragonfly, "蝴蝶": E.cr_butterfly, "歸鳥": E.cr_flock,
            "游魚": M.cr_fish, "鶴": M.cr_crane, "螢火": M.cr_firefly}
GROUND = {"石": M.g_rock, "小亭": M.g_pavilion, "小舟": M.g_boat, "茶具": M.g_teaset, "燈籠": M.g_lantern,
          "漣漪": M.g_ripples, "小橋": M.g_bridge, "油紙傘": M.g_umbrella, "茅屋": M.g_hut}
CATS = {"sky": SKY, "plant": PLANT, "creature": CREATURE, "ground": GROUND}
CAT_NAME = {"sky": "天色", "plant": "植物", "creature": "小生靈", "ground": "地景"}

PAINT_ORDER = ["lemon", "scarlet", "sky", "violet", "bronze", "sepia"]
TONE_ORDER = {"faint": 0, "pale": 1, "mid": 2, "dense": 3}


def element(cat, name, seed=0):
    """回傳畫幅座標下的筆觸：植物原生按版面生成；天色 / 小生靈 / 地景從設計座標等比放進各自的區。
    單一濃度版面（layout.flat）：換上 elements_flat 的改寫版，所有筆一律原液（tone=dense）、不濕中濕（soft=0）。"""
    lay = LY.get()
    fn = (lay.flat and F.FLAT.get(name)) or CATS[cat][name]
    seq = fn(seed) if cat == "plant" else LY.fit_strokes(fn(), cat, name)
    if lay.flat:
        seq = [replace(st, tone="dense", soft=0.0) for st in seq]
    if cat == "ground":                 # 地景器物也坐在地上：墨的最下緣對齊畫框底（和植物根部同一條線）
        seq = E.root(seq)
    return LY.guard(seq)


def compose(sky=None, plant=None, creature=None, ground=None, seed=0):
    """單支筆方案：四題都答完後，全部筆觸按顏料由淺到深排序（檸檬黃 → 猩紅 → 天藍青 → 紫群青 → 青銅綠 → 烏賊墨），
    同色內按濃淡由淡到濃。這樣每換一次色只洗一次筆，筆裡的殘色也總是比下一個顏色淺。
    （夕陽、朝霞等原本的濕中濕會變成乾後疊色：檸檬黃先、猩紅後，視覺上是橙色，效果相近。）"""
    allst = []
    for cat, name in (("sky", sky), ("plant", plant), ("creature", creature), ("ground", ground)):
        if name:
            allst += element(cat, name, seed)
    seq = sorted(allst, key=lambda s: (PAINT_ORDER.index(s.paint), TONE_ORDER[s.tone]))
    prev = None
    for st in seq:                                              # 換色後第一筆一定要蘸色
        if st.paint != prev:
            st.dip = True
        prev = st.paint
    return seq


def compose_step(cat, name, seed=0, prev_paint=None):
    """逐題作畫：觀眾每答完一道畫面題，就只畫這一個元素（先答先畫，不用等四題都答完）。
    天色保留內部濕中濕順序；其他元素內部按顏料分組、淡 → 濃。
    prev_paint 是機器人手上那支筆的顏料：若與第一筆相同就不用換筆。
    代價：比四題答完再統一排序多換 2～4 次筆（約多 30～60 秒）。"""
    seq = element(cat, name, seed)
    if cat != "sky":
        seq = sorted(seq, key=lambda s: (PAINT_ORDER.index(s.paint), TONE_ORDER[s.tone]))
    prev = prev_paint
    for st in seq:
        if st.paint != prev:
            st.dip = True
        prev = st.paint
    return seq


def render(sky=None, plant=None, creature=None, ground=None, seed=0, seal="安", box=False):
    cv = LY.canvas(seed + 1, box=box)
    for st in compose(sky, plant, creature, ground, seed):
        cv.paint(st)
    if seal:
        cv.seal(E.SEAL[0], E.SEAL[1], E.SEAL[2], seal)
    return cv


def to_img(cv, scale=0.5, label=""):
    from PIL import Image, ImageDraw, ImageFont
    im = cv2.resize(np.clip(cv.img * 255, 0, 255).astype(np.uint8), None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_AREA)
    pil = Image.new("RGB", (im.shape[1] + 20, im.shape[0] + 60), "white")
    pil.paste(Image.fromarray(im), (10, 50))
    f = ImageFont.truetype("/usr/share/fonts/truetype/arphic-bkai00mp/bkai00mp.ttf", 34)
    ImageDraw.Draw(pil).text((14, 6), label, font=f, fill=(40, 40, 40))
    return pil


def sheet(imgs, cols, path):
    from PIL import Image
    w, h = imgs[0].size
    rows = (len(imgs) + cols - 1) // cols
    out = Image.new("RGB", (cols * w, rows * h), "white")
    for i, im in enumerate(imgs):
        out.paste(im, ((i % cols) * w, (i // cols) * h))
    out.save(path)


def stroke_stats(seq):
    import math
    L = sum(sum(math.dist(a, b) for a, b in zip(s.pts, s.pts[1:])) for s in seq)
    return len(seq), L


def cmd_sheets():
    for cat, reg in CATS.items():
        imgs = []
        for name in reg:
            kw = {cat: name}
            cv = render(**kw, seal=None, box=True)
            n, L = stroke_stats(cv.strokes)
            imgs.append(to_img(cv, 0.4, f"{name} {n}筆"))
        sheet(imgs, 5, OUT / f"catalog_{cat}.png")
        print("寫出", OUT / f"catalog_{cat}.png")


def cmd_export(n_seeds=5):
    base = OUT / "assets"
    count = 0
    for cat, reg in CATS.items():
        d = base / cat
        d.mkdir(parents=True, exist_ok=True)
        for name in reg:
            seeds = range(n_seeds) if cat == "plant" else [0]
            for sd in seeds:
                seq = element(cat, name, sd)
                lay = LY.get()
                data = {"category": CAT_NAME[cat], "name": name, "seed": sd, "n_strokes": len(seq),
                        "canvas_mm": [lay.w, lay.h], "box_mm": lay.box, "hole": lay.hole,
                        "strokes": [{"paint": s.paint, "tone": s.tone, "dip": s.dip, "soft": s.soft,
                                     "pts": s.pts, "press": s.press} for s in seq]}
                fn = d / (f"{name}_s{sd}.json" if cat == "plant" else f"{name}.json")
                fn.write_text(json.dumps(data, ensure_ascii=False))
                count += 1
    print(f"導出 {count} 個素材檔到 {base}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sheets"
    if cmd == "sheets":
        cmd_sheets()
    elif cmd == "export":
        cmd_export()
    elif cmd == "one":
        s, p, c, g = sys.argv[2:6]
        sd = int(sys.argv[6]) if len(sys.argv) > 6 else 0
        cv = render(s, p, c, g, sd)
        name = OUT / f"one_{s}_{p}_{c}_{g}_{sd}.png"
        cv.save(name)
        print(name, len(cv.strokes), "筆")
