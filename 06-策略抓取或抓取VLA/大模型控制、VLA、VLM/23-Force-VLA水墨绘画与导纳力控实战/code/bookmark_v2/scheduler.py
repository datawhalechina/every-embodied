"""即答即畫的作畫調度（單支筆）。

規則：
  1. 觀眾答完一道畫面題，該元素的筆觸立刻進入待畫池；機器人空閒就馬上開畫。
  2. 機器人每畫完一筆就看一眼待畫池：
     - 手上的顏色在池裡還有 → 繼續畫這個顏色（不洗筆）；
     - 沒有了 → 洗筆，換成池裡『最淺』的顏色（同色內先淡後濃）。
  3. 因為觀眾答題（十幾秒）比機器人畫一個元素（一兩分鐘）快得多，池裡通常同時有好幾個元素，
     自然就能按顏色合併，洗筆次數接近『全部答完再畫』，但第一題一答完就已經在畫了。
"""
import math

from catalog import PAINT_ORDER, TONE_ORDER, element

SPEED, HOP, DIP, WASH = 25.0, 0.8, 2.0, 20.0      # mm/s、每筆抬落、蘸色、洗筆（秒，待實機標定）


def stroke_time(s):
    return sum(math.dist(a, b) for a, b in zip(s.pts, s.pts[1:])) / SPEED + HOP + (DIP if s.dip else 0)


class Scheduler:
    def __init__(self):
        self.pool = []            # 待畫筆觸
        self.brush = None         # 筆上目前的顏色
        self.done = []

    def add(self, cat, name, seed=0):
        """觀眾答完一道畫面題時呼叫。"""
        self.pool += element(cat, name, seed)

    def next_stroke(self):
        """機器人畫完一筆後呼叫，取下一筆；回傳 (筆, 是否需要先洗筆)。池空回傳 (None, False)。"""
        if not self.pool:
            return None, False
        same = [s for s in self.pool if s.paint == self.brush]
        wash = not same
        cand = same if same else self.pool
        st = min(cand, key=lambda s: (PAINT_ORDER.index(s.paint), TONE_ORDER[s.tone]))
        self.pool.remove(st)
        if wash:
            st.dip = True
            self.brush = st.paint
        self.done.append(st)
        return st, wash


def simulate(answers, read_s=7.0, think_s=9.0, entry_s=16.0):
    """answers: [(cat 或 None, name)]，依出題順序。回傳 (總時長秒, 洗筆次數, 第一筆開始秒)。"""
    t_answer, events = entry_s, []
    for cat, name in answers:
        t_answer += read_s + think_s
        if cat:
            events.append((t_answer, cat, name))
    sch, t, washes, first = Scheduler(), 0.0, 0, None
    i = 0
    while True:
        while i < len(events) and events[i][0] <= t:
            sch.add(events[i][1], events[i][2], 1)
            i += 1
        st, wash = sch.next_stroke()
        if st is None:
            if i >= len(events):
                break
            t = events[i][0]
            continue
        if first is None:
            first = t
        if wash:
            washes += 1
            t += WASH
        t += stroke_time(st)
    return t, washes, first


if __name__ == "__main__":
    from itertools import product
    import quiz_data as Q
    rows = []
    for th, sets in Q.SETS.items():
        for qs in sets:
            ws, ts, fs = [], [], []
            for combo in product(range(4), repeat=4):
                k = iter(combo)
                ans = [(q["draw"], q["options"][next(k)][1]) if q["draw"] else (None, None) for q in qs["questions"]]
                t, w, f = simulate(ans)
                ts.append(t); ws.append(w); fs.append(f)
            ts.sort()
            rows.append((qs["title"], sum(ws) / len(ws), ts[128] / 60, fs[0]))
            print(f"{th}·{qs['title']}: 洗筆平均 {sum(ws) / len(ws):.1f} 次，全程中位 {ts[128] / 60:.1f} 分，"
                  f"第一筆在開始後 {fs[0]:.0f} 秒落下")
