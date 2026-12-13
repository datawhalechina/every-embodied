"""便籤 AI：根據體驗者的問答，寫一段「心理鏡像」式的回饋 + 一句原創詩 + 推薦一枚印章。

回饋會印在便籤上，也會被語音朗讀，所以要短句、有呼吸、不拗口。

用法：
  system, user = build_prompt(theme, qset, answers)
  → 交給任意大模型 API，要求只回 JSON
  → note, errs = parse_and_check(回覆文字)；errs 非空就重試（最多 2 次），仍失敗用 FALLBACK
  → print(render_note(note, theme))  → 便籤打印

提示詞裡會附上不畫題每個選項背後的「線索」（quiz_data 的 "read"），只給模型參考，不會出現在便籤上。
"""
import json
import re

# 展台桌邊擺放的印章：
#   SEALS     —— AI 只從這些裡推薦（名稱不可更改）
#                說明的第一個短句（第一個逗號前）同時是伺服器在沒接入大模型時用的推薦理由，須 8～20 字、可直接接在
#                「推薦你蓋上「某印章」——」後面朗讀
#   SEALS_ALL —— 桌上實際擺放的全部印章（其餘幾枚是通用祝福，留給觀眾按喜好自己挑）
SEALS = {
    "青雲直上": "願你走向心裡想去的高處，給不肯將就、願意選難走的路的人",
    "開卷": "願你在字裡行間遇見自己，給愛想、愛把心事寫下來的人",
    "厚德載物": "願你接住別人時也被好好接住，給總先替別人著想、把責任扛在肩上的人",
    "藏巧於拙": "願你的安靜也被看見，給習慣把心事和本事都收得很深的人",
    "隨緣": "願你鬆手的時候一身輕，給懂得允許自己停下、順其自然的人",
    "喜樂": "願你的笑也照亮自己，給渴望與人靠近、總把溫暖帶給別人的人",
    "如願": "願心裡那個願望慢慢靠近，給還在等待、仍然相信的人",
}
SEALS_ALL = ["青雲直上", "學無止境", "財", "壽", "福貓", "開卷", "厚德載物", "藏巧於拙", "隨緣", "喜樂", "如願", "福"]

SYSTEM = """你是「心境書籤」的回饋者：一位成熟、溫和、聽得懂弦外之音的藝術引導者。
體驗者剛在一台水墨繪畫機械臂旁，回答了幾個情境小問題；他回答的同時，機械臂把他選的風景一筆一筆畫成了一張書籤。
現在請你寫一張小便籤給他。這段文字會印出來，也會被朗讀給他聽。

【怎麼讀他】
- 每個情境都是一面鏡子：他挑的不只是風景和動作，也是此刻的心情。
- 最重要的是標了「★」的那一題，其次是另一道沒有畫進書籤的題。它們後面附有「線索」，是這個選擇可能透露的心情，只供你參考：
  要把它化成畫面和體貼說出來，不可照抄、不可複述線索裡的詞句。
- 把兩道沒畫的題放在一起看，留意它們之間的一致或落差。例如嘴上說「還行」，卻把燈留給了還沒回來的人；
  表面平靜，心裡卻盼著有人回頭看一眼。這份落差，往往就是他沒說出口的部分。
- 線索只是可能，不是結論。說的時候留分寸，可以用「也許」「好像」，不下定論。

【評語】40～70 個漢字，用「你」稱呼對方。三層意思，自然連成一段：
1. 輕輕點破：一兩句，說出他沒說出口的那份心情或兩難。是看見，不是分析。
2. 意象承載：把他畫進書籤的一兩個意象（例如「被雨壓彎、又慢慢直起來的竹」「船頭垂釣的漁人」）當作這份心情的容器，寫進去。
3. 溫柔接納：最後一句允許、接住，不給建議，不催他改變。
語氣與節奏：
- 克制、敏銳、有文學質感。句子要短，逗號就是朗讀時的呼吸；不要拗口的長句，也不要書面腔。
- 不要：雞湯和低幼的話（「抱抱你」「加油哦」「你最棒」）、心理學術語（「依附」「防禦」「投射」「創傷」「內在小孩」）、
  性格診斷（「你是一個……的人」「你就是……型」）、說教和建議（「你應該」「要學會」）、渲染痛苦的沉重字眼。
- 不提「測試」「選項」「題目」「回答」「你選了」「心理學」「分析」。
- 盡量不用感嘆號。
可以參考的分寸（只示意語氣，不要套用句式）：
- 不好：「你是一個很善良的人，記得要好好愛自己哦！」
- 好：「湖面那樣平，你卻想看清楚，自己是不是累了。荷的根在泥裡，花還是開在水上；累了，就在湖邊多坐一會兒。」

【詩】原創兩句，不可引用或化用古人成句。
- 體裁二選一：五言兩句（每句 5 字，共 10 字）或七言兩句（每句 7 字，共 14 字）。
- 每句字數必須嚴格相等，句內不加任何標點。
- 用他畫裡的意象，寫評語裡的那份心情：第一句寫景，第二句落到心上；含蓄、有留白，最好押韻、對仗。
- 可以有一點淡淡的惆悵，但要收在安頓、鬆開或一點微光上，不寫悲苦。

【印章】只能從下面的清單裡選一枚，名稱一字不差：
{seals}
- 依據「★」那題和你寫的評語來選，讓它像這段話的落款。
- 推薦理由：8～20 個漢字，接在「推薦你蓋上「某印章」——」之後讀起來要通順，像一句輕聲的祝願，例如「願你接住別人時也被好好接住」。

一律使用繁體中文。只輸出一個 JSON 對象，不要任何其他文字：
{{"評語": "……", "詩體": "五言" 或 "七言", "詩": ["第一句", "第二句"], "印章": "清單中的名稱", "推薦理由": "……"}}"""

USER_TMPL = """主題：{theme}（{title}）
情境：{intro}

畫進書籤的風景：{scene}

他的回答（★ 是最能看出此刻心境的一題）：
{qa}"""

FALLBACK = {"評語": "你一路走得很認真，有些話沒說出口，也都算數。願這張書籤夾在你常翻的那一頁，提醒你偶爾停下來，看看自己。",
            "詩體": "七言", "詩": ["竹影隨風彎又直", "心事入紙自安然"],
            "印章": "開卷", "推薦理由": "願你在字裡行間遇見自己"}

CLOSING = "當然，桌上的印章，也可以按自己的喜歡來挑。"
HAN = re.compile(r"[一-鿿]")
CAT_NAME = {"sky": "天色", "plant": "植物", "creature": "小生靈", "ground": "地景"}


# 沒接入大模型時的便籤：按「★」那題的心理反應（quiz_data.KEY_PATTERN：內收 / 承擔 / 渴望 / 允許）
# 選一段鏡像式評語，把觀眾畫進書籤的植物寫進去；印章與 server.py 的 KEY_SEAL 一致。
PLANT_IMAGE = {"竹": "被風吹彎又直起來的竹", "蘭": "在角落安靜開著的蘭", "梅": "冷天裡也開著的梅",
               "蘆葦": "隨風彎下又站好的蘆葦", "柳": "垂向水面、輕輕擺著的柳", "松": "獨自站了很多年的松",
               "荷": "根在泥裡、花在水上的荷", "紫藤": "一串一串垂下來的紫藤", "菊": "在門前等著的菊"}
FALLBACK_BY_KEY = [
    ("藏巧於拙", "有些事，你習慣自己收好，不讓人看見。像{img}，不聲不響，卻一直都在。累的時候，停一停也沒關係。"),
    ("厚德載物", "你總先想到別人，把重的那一份留給自己。{img}，也有撐得很累的時候；那份辛苦，有人看見了。"),
    ("喜樂", "你心裡有些話，一直在等一個人來聽。像{img}，安安靜靜地在那裡。願你身邊，有人肯停下來。"),
    ("隨緣", "你懂得讓自己慢下來，不急著把每件事都想清楚。像{img}，不爭，也不急，自有它的樣子。這份鬆，很難得。"),
]
FALLBACK_POEM = ("七言", ["一紙清風入畫來", "半生心事待花開"])


def fallback_note(theme, qset, answers):
    """沒有大模型（或重試仍不合格）時的便籤，同樣通過 parse_and_check。"""
    key_i = next((i for i, q in enumerate(qset["questions"]) if q.get("key")), None)
    a = answers[key_i] if key_i is not None and key_i < len(answers) else 3
    seal, tmpl = FALLBACK_BY_KEY[a % 4]
    plant = next((q["options"][x][1] for q, x in zip(qset["questions"], answers) if q["draw"] == "plant"), "竹")
    return {"評語": tmpl.format(img=PLANT_IMAGE.get(plant, "畫裡的那片風景")), "詩體": FALLBACK_POEM[0],
            "詩": list(FALLBACK_POEM[1]), "印章": seal, "推薦理由": SEALS[seal].split("，")[0]}


def build_prompt(theme, qset, answers):
    lines, scene = [], []
    for i, (q, a) in enumerate(zip(qset["questions"], answers), 1):
        text, elem = q["options"][a]
        star = "★ " if q.get("key") else ""
        line = f"{i}. {star}{q['q']}\n   → {text}"
        if q["draw"]:
            line += f"（畫進書籤：{elem}）"
            scene.append(f"{CAT_NAME[q['draw']]}「{elem}」")
        elif q.get("read"):
            line += f"\n   線索：{q['read'][a]}"
        lines.append(line)
    seals = "\n".join(f"- {k}：{v}" for k, v in SEALS.items())
    system = SYSTEM.format(seals=seals)
    user = USER_TMPL.format(theme=theme, title=qset["title"], intro=qset["intro"], scene="、".join(scene),
                            qa="\n".join(lines))
    return system, user


def parse_and_check(text):
    """回傳 (note, 錯誤列表)。錯誤列表為空才可用。"""
    errs = []
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, ["找不到 JSON"]
    try:
        note = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return None, [f"JSON 解析失敗：{e}"]
    review, form, poem = note.get("評語", ""), note.get("詩體"), note.get("詩", [])
    n = len(HAN.findall(review))
    if not 40 <= n <= 70:
        errs.append(f"評語 {n} 字，應為 40～70")
    if form not in ("五言", "七言"):
        errs.append("詩體應為 五言 或 七言")
    want = 5 if form == "五言" else 7
    if not (isinstance(poem, list) and len(poem) == 2):
        errs.append("詩應為兩句")
    else:
        for line in poem:
            if len(line) != want or len(HAN.findall(line)) != want:
                errs.append(f"「{line}」不是 {want} 個漢字（或含標點）")
    if note.get("印章") not in SEALS:
        errs.append(f"印章「{note.get('印章')}」不在清單內")
    r = len(HAN.findall(note.get("推薦理由", "")))
    if not 6 <= r <= 24:
        errs.append(f"推薦理由 {r} 字，應為 8～20")
    return note, errs


def wrap(text, width):
    return [text[i:i + width] for i in range(0, len(text), width)]


def render_note(note, theme, width=16):
    """便籤打印排版（熱敏紙約 16 個全形字寬）。"""
    rec = f"推薦你蓋上「{note['印章']}」——{note['推薦理由']}。"
    return "\n".join([f"【{theme}】", "", *wrap(note["評語"], width), "",
                      *[f"　　{s}" for s in note["詩"]], "",
                      *wrap(rec, width), *wrap(CLOSING, width)])


if __name__ == "__main__":
    from quiz_data import SETS
    qs = SETS["相逢"][1]                    # 屋簷下
    ans = [0, 1, 1, 1, 3, 1]
    s, u = build_prompt("相逢", qs, ans)
    print("===== SYSTEM =====\n" + s + "\n\n===== USER =====\n" + u)
    demo = ('{"評語": "你總先往裡讓一讓，把乾的地方留給別人，也盼著這份陪伴有人記得。那竿被雨壓彎的竹，'
            '正慢慢直起來；不急，你也可以慢慢來。", "詩體": "七言", "詩": ["簷下一竿風雨竹", "雲開猶記共聽時"], '
            '"印章": "厚德載物", "推薦理由": "願你接住別人時也被好好接住"}')
    note, errs = parse_and_check(demo)
    print("\n===== 示範輸出（檢查：" + ("通過" if not errs else "；".join(errs)) + "）=====")
    print(render_note(note, "相逢"))
    for name, desc in SEALS.items():                 # 說明首句會被伺服器拿來當推薦理由
        reason = desc.split("，")[0]
        assert 8 <= len(HAN.findall(reason)) <= 20, (name, reason)
    fb, fb_errs = parse_and_check(json.dumps(FALLBACK, ensure_ascii=False))
    assert not fb_errs, fb_errs
    for th, sets in SETS.items():                       # 每套題 × ★題四種反應 × 九種植物，備用便籤都要合格
        for qset in sets:
            pi = next(i for i, q in enumerate(qset["questions"]) if q["draw"] == "plant")
            for k in range(4):
                for p in range(4):
                    ans = [0] * 6
                    ans[pi], ans[1] = p, k
                    _, e = parse_and_check(json.dumps(fallback_note(th, qset, ans), ensure_ascii=False))
                    assert not e, (th, qset["title"], k, p, e)
    for plant in PLANT_IMAGE:
        for _, tmpl in FALLBACK_BY_KEY:
            n = len(HAN.findall(tmpl.format(img=PLANT_IMAGE[plant])))
            assert 40 <= n <= 70, (plant, n)
    print("\n印章說明首句、FALLBACK、備用便籤（全部組合）皆通過校驗")
