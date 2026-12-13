"""檢查題庫並生成可讀文檔 測試題.md。"""
from pathlib import Path

from quiz_data import DRAW, ENTRY, SETS
from note_prompt import SEALS, SYSTEM

LET = "ABCD"
NAME = {"sky": "天色", "plant": "植物", "creature": "小生靈", "ground": "地景"}
for theme, sets in SETS.items():
    for qs in sets:
        qq = qs["questions"]
        assert sum(1 for q in qq if q.get("key")) == 1, qs["title"]
        assert sorted(q["draw"] for q in qq if q["draw"]) == sorted(DRAW), qs["title"]
        for q in qq:
            if q["draw"]:
                names = [o[1] for o in q["options"]]
                assert len(set(names)) == 4 and set(names) <= set(DRAW[q["draw"]]), q["q"]
print("檢查通過")

md = ["# 心境書籤 · 測試題", "",
      "- 開場題選主題；每個主題兩套題輪流出（同一主題第 1、3、5… 位觀眾做第一套，第 2、4、6… 位做第二套）。",
      "- 每套 6 題：🎨 決定畫面（天色 / 植物 / 小生靈 / 地景器物），✦ 不畫，只交給 AI 寫評語參考。",
      "- 出題順序：第 1 題一定是畫面題（選完機器人就開畫），不畫的題放在中間，最後一題也是畫面題。",
      "- 印章不出題：便籤 AI 只從 7 枚『能從測驗看出來的品質』印章裡推薦一枚；其餘通用祝福章（財、壽、福、福貓、學無止境）留給觀眾自己挑。",
      "- 括號裡是該選項對應的畫面元素（觀眾看不到）。", "", "## 開場", "", f"**{ENTRY['q']}**", ""]
md += [f"- {LET[i]}　**{w}**　<sub>{sub}</sub>" for i, (w, sub, th) in enumerate(ENTRY["options"])]
for theme, sets in SETS.items():
    md += ["", "---", "", f"## {theme}"]
    for k, qs in enumerate(sets):
        md += ["", f"### 第{'一二'[k]}套 · {qs['title']}", "", f"> {qs['intro']}", ""]
        for n, q in enumerate(qs["questions"], 1):
            tag = f"🎨 {NAME[q['draw']]}" if q["draw"] else "✦"
            md += [f"**{n}. {q['q']}**　{tag}", ""]
            md += [f"- {LET[i]}　{t}" + (f"　（{e}）" if e else "") for i, (t, e) in enumerate(q["options"])]
            md.append("")
md += ["---", "", "## 便籤 AI 的提示詞", "", "見 `note_prompt.py`。系統提示如下：", "", "```", SYSTEM.format(seals="\n".join(f"- {k}：{v}" for k, v in SEALS.items())), "```"]
Path(__file__).with_name("測試題.md").write_text("\n".join(md))
print("已生成 測試題.md")
