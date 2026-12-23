"""海外調教馬（v2026-12-23c）。docs/overseas_2026-12-23.md

AI は日本での走りしか知らないので、海外から来た馬は「初出走」と同じ扱いになり、勝率が1〜2%に張り付いていた
（2024〜2026 の22頭: AI の勝率の合計 0.5勝・実際 4勝）。
JRA が G1 の前に公表するプレレーティング（海外馬にも付く）を、同じレースの日本馬のレーティングと AI の勝率を物差しにして勝率に直す。
日本馬どうしの順番と比率は変えない（日本馬のレーティングは AI に足しても良くならなかった）。オッズは使わない。
"""
import functools
import html
import logging
import re

import numpy as np

logger = logging.getLogger('keiba_ebye')

B = .155          # レーティング1ポンドあたりの log(勝率)。日本馬だけ（2024〜2026 の G1）で決めた。海外馬の結果は使っていない
FILLY = 4         # 牝馬の斤量差（2kg ≒ 4ポンド）
URL = 'https://www.jra.go.jp/datafile/ranking/g1/{y}/{s}.html'
# レース名（一部一致・長い名前と略称の両方）→ JRA のページ名
SLUG = [(r'フェブラリー', 'feb'), (r'高松宮', 'takamatsu'), (r'大阪杯', 'osaka'), (r'桜花賞', 'ouka'), (r'皐月賞', 'satsuki'),
        (r'天皇賞.{0,2}春', 'haruten'), (r'天皇賞.{0,2}秋', 'akiten'), (r'NHKマイル', 'nmc'), (r'ヴィクトリア', 'victoria'),
        (r'優駿牝馬|オークス', 'oaks'), (r'東京優駿|日本ダービー', 'derby'), (r'安田記念', 'yasuda'), (r'宝塚記念', 'takara'),
        (r'スプリンターズ', 'sprint'), (r'秋華賞', 'shuka'), (r'菊花賞', 'kikka'), (r'エリザベス', 'eliza'),
        (r'マイルチャンピオン|マイルCS', 'mile'), (r'ジャパンカップ|ジャパンC', 'jc'), (r'チャンピオンズ', 'cc'),
        (r'阪神ジュベナイル|阪神JF', 'hjf'), (r'朝日杯', 'afs'), (r'ホープフル', 'hopeful'), (r'有馬記念', 'arima')]


def is_foreign(horse_id) -> bool:
    """netkeiba の馬ID: 生年4桁の次が 19 の馬は海外調教馬（外国産の日本馬は 11）。"""
    return str(horse_id).split('.')[0].zfill(10)[4:6] == '19'


def slug_of(title: str) -> str:
    t = str(title or '')
    if not re.search(r'G1|GI(?!I)|GⅠ', t):
        return ''
    return next((s for p, s in SLUG if re.search(p, t)), '')


def parse(page: str) -> dict:
    """{馬名: {'v': レーティング, 'c': 国, 'r': 該当レース}}。レーティングの無い馬は入れない。"""
    txt = lambda s: re.sub(r'\s+', '', html.unescape(re.sub(r'<[^>]+>', '', s)))             # noqa: E731
    out = {}
    for tr in re.findall(r'<tr[^>]*>(.*?)</tr>', page, re.S):
        td = [txt(x) for x in re.findall(r'<td[^>]*>(.*?)</td>', tr, re.S)]
        if len(td) < 5 or td[1][:1] not in '牡牝せセ騸':
            continue
        nm = re.match(r'[ァ-ヶー・ヴ]+', td[0])
        v = [int(a) for a in re.findall(r'\d{2,3}', td[4])]
        if nm and v:
            c = re.search(r'[（(]([^）)]+)[）)]$', td[3])
            out[nm.group(0)] = {'v': max(v), 'c': c.group(1) if c else '', 'r': td[5] if len(td) > 5 else ''}
    return out


@functools.lru_cache(maxsize=8)
def _page(year: int, slug: str) -> dict:
    from src.config import http_get
    r = http_get(URL.format(y=year, s=slug), timeout=15)
    if r.status_code != 200:
        logger.warning(f'プレレーティングのページが読めない: {slug} HTTP {r.status_code}')
        return {}
    return parse(r.content.decode('cp932', 'replace'))


def ratings(title: str, date, names, ids) -> dict:
    """このレースのレーティング表。海外馬がいない・G1 でない・読めないときは {}（海外馬がいないレースでは通信しない）。"""
    s = slug_of(title)
    if not s or not any(is_foreign(i) for i in ids):
        return {}
    try:
        t = _page(int(date.year), s)
    except Exception as e:
        logger.warning(f'プレレーティングの取得に失敗: {e}')
        return {}
    ns = {str(n).strip() for n in names}
    t = {k: v for k, v in t.items() if k in ns}
    return t if len(t) >= 4 else {}


def shift(p, foreign, v, seen) -> np.ndarray:
    """log(勝率) に足す量。p: AI の勝率・foreign: 海外馬か・v: レーティング（牝馬は +4 済み・無ければ NaN）・seen: JRA で走ったことがあるか。
    日本馬のレーティング持ちが3頭いなければ動かさない。JRA で走ったことがある海外馬は、AI の勝率とレーティングの見立てを半々にする。"""
    p, v = np.clip(np.asarray(p, float), 1e-6, 1), np.asarray(v, float)
    foreign, seen = np.asarray(foreign, bool), np.asarray(seen, bool)
    lp, d = np.log(p), np.zeros(len(p))
    jp = ~foreign & np.isfinite(v)
    if jp.sum() < 3:
        return d
    for i in np.where(foreign & np.isfinite(v))[0]:
        d[i] = (lp[jp].mean() + B * (v[i] - v[jp].mean()) - lp[i]) * (.5 if seen[i] else 1)
    return d


def memo(name: str, table: dict) -> str:
    """カードに出す1行。"""
    q = table.get(str(name).strip())
    if not q:
        return '🌍海外馬: 日本での走りが無く、力を測れていません。勝率は参考まで'
    return f"🌍海外馬{('（' + q['c'] + '）') if q['c'] else ''}: 国際レーティング{q['v']}{('・' + q['r']) if q['r'] else ''}"
