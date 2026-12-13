"""每套題出 4 張預覽：第 k 張用『天色第 k 項、植物第 k+1 項、小生靈第 k+2 項、地景第 k+3 項』，
4 張剛好把這套題的 16 個畫面選項各用一次。另統計全部 8 x 256 種畫面的筆數與時間。"""
import math
from itertools import product

from catalog import OUT, compose, render, sheet, to_img
from quiz_data import SETS

SPEED, HOP, DIP, SWAP = 25.0, 0.8, 2.0, 15.0     # mm/s、每筆抬落 s、每次蘸色 s、換筆 s（待實機標定）
ORDER = ["sky", "plant", "creature", "ground"]


def est(seq):
    t, prev = 0.0, None
    for s in seq:
        t += sum(math.dist(a, b) for a, b in zip(s.pts, s.pts[1:])) / SPEED + HOP
        if s.paint != prev:
            t += SWAP
            prev = s.paint
        if s.dip:
            t += DIP
    return t


all_imgs, times = [], []
seed = 0
for theme, sets in SETS.items():
    for qs in sets:
        dq = {q["draw"]: q for q in qs["questions"] if q["draw"]}
        imgs = []
        for k in range(4):
            pick = {c: dq[c]["options"][(k + i) % 4][1] for i, c in enumerate(ORDER)}
            seed += 1
            cv = render(**pick, seed=seed, seal=["安", "暖", "野", "遠"][k], box=True)
            label = f"{pick['sky']}·{pick['plant']}·{pick['creature']}·{pick['ground']}"
            im = to_img(cv, 0.4, label)
            imgs.append(im)
        sheet(imgs, 4, OUT / f"set_{theme}_{qs['title']}.png")
        all_imgs += imgs
        for combo in product(range(4), repeat=4):
            pick = {c: dq[c]["options"][combo[i]][1] for i, c in enumerate(ORDER)}
            times.append((est(compose(**pick, seed=sum(combo))), theme, qs["title"], pick))
        print("完成", theme, qs["title"])
times.sort(key=lambda r: r[0])
ts = [t for t, *_ in times]
print(f"\n全部 {len(ts)} 種畫面：中位 {ts[len(ts) // 2] / 60:.1f} 分，最快 {ts[0] / 60:.1f} 分，最慢 {ts[-1] / 60:.1f} 分")
print("最慢：", times[-1][1:], "\n最快：", times[0][1:])
for theme, sets in SETS.items():
    for qs in sets:
        sub = sorted(t for t, th, ti, _ in times if ti == qs["title"])
        print(f"  {theme}·{qs['title']}: 中位 {sub[128] / 60:.1f} 分（{sub[0] / 60:.1f}–{sub[-1] / 60:.1f}）")
