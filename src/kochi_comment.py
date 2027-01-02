"""高知の「レース後コメント」（高知けいば公式・騎手が1頭ずつ話したもの）から、前走の一言の型を付ける（2027-01-02〜・表示専用）。

高知ファイナルの投稿だけで使う。勝率・◎・期待値には入れない。コメントの本文は保存も表示もしない（型の名前だけ）。
  🐢前走出遅れ        … 出遅れ・ゲートの失敗を話していた
  🔁叩いて良くなる型  … 休み明け・久々・「叩いて」「使ってから」「これから」と話していた（次走は売れすぎ）
数字は docs/column_2027-01-02.md。読めないときはタグが付かないだけ。
"""
import datetime
import html as _html
import re
import time

from src.config import http_get

URL = 'https://www.keiba.or.jp/?postracecomment={d}{r}'   # 例 2026122011 = 2026/12/20 の 11R
MAX_DAYS = 60        # 前走からこの日数まで（検証と同じ）
BUDGET_SEC = 60      # 全部で使う時間の上限

LATE = '🐢前走出遅れ'
USE = '🔁叩いて良くなる型'

_LATE = re.compile(r'出遅|出負け|立ち遅|(?:ゲート|スタート)(?:を|が|で|も|は|の)?[^。、]{0,14}'
                   r'(?:悪(?!くな)|遅|出られ|出れ(?:な|ま|ず|て(?:い|お)れば|たら|ば)|出な|出せ(?:な|ま|ず)|決まら|決めら|つまず|躓|滑|もう少し|もうちょっと|早く|'
                   r'ロス|失敗|暴れ|下手|課題|立ち上|あお|甘|苦手)')
_USE = re.compile(r'(?<!から)(?<!押して)叩(?:い|か|き)|(?<!脚を)(?<!脚は)(?<!脚も)(?<!足を)使って(?:いけば|いって|いった|良く|よく|から|いく|もら)|'
                  r'使いつつ|一度使|一回使|1回使|使われ|休み明け|久々|久しぶり|これから')


def classify(text: str) -> list:
    """コメント1つ → 型の名前のリスト（無ければ空）。"""
    t = re.sub(r'\s+', '', text or '').split('この記事は')[0]
    return [n for n, p in ((LATE, _LATE), (USE, _USE)) if p.search(t)]


def parse_comments(page: str) -> dict:
    """レース後コメントのページ → {馬番: (馬名, コメント)}。"""
    i = page.find('レース成績表', max(0, page.find('<body')))
    if i < 0:
        return {}
    t = page[i:]
    j = t.find('この記事は')
    t = t[:j] if j > 0 else t[:40000]
    t = re.sub('<[^>]+>', '', re.sub(r'<br[^>]*>|</p>', '\n', t))
    t = re.sub(r'[ \t\u3000\xa0]+', ' ', _html.unescape(t))
    ms = list(re.finditer(r'(?m)^\s*(\d{1,2})\s*番\s*(\S+)\s+(\S+?)騎手\s*', t))
    return {int(m.group(1)): (m.group(2), t[m.end():ms[k + 1].start() if k + 1 < len(ms) else None].strip())
            for k, m in enumerate(ms)}


def last_runs(phtml: str) -> dict:
    """馬柱ページ → {馬番: 前走のレースID}（取消・除外は飛ばして、実際に走った一番新しいレース）。"""
    out = {}
    for row in re.findall(r'<tr class="HorseList.*?</tr>', phtml or '', re.S):
        w = [re.sub(r'\D', '', re.sub('<[^>]+>', '', v)) for v in re.findall(r'<td class="Waku"[^>]*>(.*?)</td>', row, re.S)]
        if not w or not w[-1]:
            continue
        for p in re.findall(r'<td class="Past[^"]*"[^>]*>(.*?)</td>', row, re.S):
            n = re.search(r'class="Num">\s*(\d+)', p)
            r = re.search(r'/race/(\d{12})', p)
            if n and r:
                out[int(w[-1])] = r.group(1)
                break
    return out


def attach(horses: list, phtml: str, race_id: str, get=None) -> int:
    """出走馬に '前走コメント型' を付ける。付いた頭数を返す。"""
    get = get or (lambda u: http_get(u, timeout=10, retries=1))
    day = datetime.date(int(race_id[:4]), int(race_id[6:8]), int(race_id[8:10]))
    prev, pages, n, t0 = last_runs(phtml), {}, 0, time.time()
    for h in horses:
        rid = prev.get(h['馬番'])
        if not rid or rid[4:6] != '54' or not 0 < (day - datetime.date(int(rid[:4]), int(rid[6:8]), int(rid[8:10]))).days <= MAX_DAYS:
            continue
        if rid not in pages:
            if time.time() - t0 > BUDGET_SEC:
                break
            try:
                r = get(URL.format(d=rid[:4] + rid[6:10], r=rid[10:12]))
                pages[rid] = parse_comments(r.content.decode('utf-8', 'replace')) if r.status_code == 200 else {}
            except Exception:
                pages[rid] = {}
            time.sleep(0.5)
        for name, c in pages[rid].values():
            if name == h['馬名']:
                h['前走コメント型'] = classify(c)
                n += 1
    return n
