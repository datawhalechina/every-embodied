"""全部 4x4x4 = 64 種畫面（印章不影響軌跡）的筆數與時間估計。"""
import math
from itertools import product
from elements import compose
SPEED, HOP, DIP, SWAP = 25.0, 0.8, 2.0, 15.0   # mm/s, 每筆抬落 s, 每次蘸色 s, 換筆 s（待實機標定）
rows = []
for q in product("ABCD", repeat=3):
    seq = compose(*q, seed=0)
    t = 0; prev = None; dips = 0; L = 0
    for s in seq:
        l = sum(math.dist(a, b) for a, b in zip(s.pts, s.pts[1:])); L += l
        t += l / SPEED + HOP
        if s.paint != prev:
            t += SWAP; prev = s.paint; s.dip = True
        if s.dip:
            t += DIP; dips += 1
    rows.append(("".join(q), len(seq), len({s.paint for s in seq}), round(L), dips, t / 60))
rows.sort(key=lambda r: r[-1])
ts = [r[-1] for r in rows]
print(f"64 組：中位 {ts[32]:.1f} 分，最快 {ts[0]:.1f} 分 ({rows[0][0]})，最慢 {ts[-1]:.1f} 分 ({rows[-1][0]})")
for name, i in [("天色", 0), ("植物", 1), ("小生靈", 2)]:
    for k in "ABCD":
        sub = [r[-1] for r in rows if r[0][i] == k]
        print(f"  {name}{k}: 平均 {sum(sub)/len(sub):.1f} 分", end="")
    print()
