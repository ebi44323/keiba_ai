"""父・母・母父を race.netkeiba の馬柱ページ（1レース1リクエスト）から読む（2026-12-22〜）。

db.netkeiba の血統ページは GitHub Actions の接続元を 403 で弾くので、初めて走る馬の血統が「不明」のままだった。
新馬戦は血統が大事な材料なのに、本番だけ父・母父なしで予想していた（学習外の新馬戦で logloss が約0.036 悪くなる）。
馬柱の表記は短い（「ハービンジャー」。学習データは「ハービンジャーHarbinger(英)」）ので、知っている名前にそろえる。
"""
import logging
import re
from collections import Counter

logger = logging.getLogger('keiba_ebye')
UNKNOWN = ('', '不明', 'nan', 'None')


def key(s) -> str:
    """表記の違いを消した名前。'ハービンジャーHarbinger(英)' と 'ハービンジャー'、'Malibu Moon' と 'MalibuMoon(米)' をそろえる。"""
    s = re.sub(r'\s|[(（][^()（）]*[)）]', '', str(s))
    m = re.match(r'([^A-Za-z]+)((?:III|II|IV)(?=$|[A-Z]))?', s)      # カナの名前。II・III は別の馬なので残す
    return m.group(1) + (m.group(2) or '') if m and m.group(1).strip(".'-") else s


def names_map(names) -> dict:
    """{そろえた名前: 学習データでいちばん多い表記}"""
    c = Counter(str(x) for x in names)
    out = {}
    for n, _ in c.most_common():
        if n not in UNKNOWN:
            out.setdefault(key(n), n)
    return out


def memo(sire, bms, sib='', comment='') -> str:
    """新馬戦のカードに出す1行。"""
    p = [a + key(b) for a, b in (('父', sire), ('母父', bms)) if str(b) not in UNKNOWN]
    return '・'.join(p + [x for x in (sib, f'調教「{comment}」' if comment else '') if isinstance(x, str) and x])


def parse_card(html: str) -> dict:
    """馬柱ページ → {馬ID(10桁): {'父','母','母父'}}（表記はページのまま）。"""
    txt = lambda v: re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', '', v).replace('&#039;', "'").replace('&amp;', '&')).strip()    # noqa: E731
    out = {}
    for c in re.findall(r'<td class="Horse_Info[^"]*"[^>]*>(.*?)</td>', html, re.S):
        h = re.search(r'/horse/(\d{6,10})', c)
        g = {k: re.search(rf'class="{k}\b[^"]*"[^>]*>(.*?)</d', c, re.S) for k in ('Horse01', 'Horse03', 'Horse04')}
        if h and g['Horse01']:
            v = {a: txt(g[b].group(1)) if g[b] else '' for a, b in (('父', 'Horse01'), ('母', 'Horse03'), ('母父', 'Horse04'))}
            out[h.group(1).zfill(10)] = {'父': v['父'], '母': v['母'], '母父': re.sub(r'^[(（]|[)）]$', '', v['母父'])}
    return out


def fetch(race_id: str) -> dict:
    """1レース分。失敗したら {}（呼び出し側は「不明」のまま進む）。"""
    from src.config import get_headers, http_get
    try:
        r = http_get(f'https://race.netkeiba.com/race/shutuba_past.html?race_id={race_id}', headers=get_headers(), timeout=10, retries=2)
        if r.status_code != 200:
            return {}
        try:
            return parse_card(r.content.decode('utf-8'))
        except UnicodeDecodeError:
            return parse_card(r.content.decode('euc-jp', errors='replace'))
    except Exception as e:
        logger.warning(f'馬柱から血統を読めない race_id={race_id}: {e}')
        return {}


class Filler:
    """知っている血統の表（{馬ID: {'父','父系','母','母系','母父','母父系'}}）の表記と系統を使って、馬柱の血統を同じ形にする。"""

    def __init__(self, peds: dict):
        v = [p for p in peds.values() if str(p.get('父', '不明')) not in UNKNOWN]
        self.name = {c: names_map(p.get(c, '') for p in v) for c in ('父', '母', '母父')}
        self.any = names_map([p.get(c, '') for p in v for c in ('父', '母父')])
        self.line = {}
        for a, b in (('母父', '母父系'), ('父', '父系')):
            for p in v:
                if str(p.get(b, '不明')) not in UNKNOWN:
                    self.line[key(p[a])] = p[b]

    def full(self, raw: dict) -> dict:
        o = {}
        for c in ('父', '母', '母父'):
            k = key(raw.get(c, ''))
            o[c] = self.name[c].get(k) or (self.any.get(k) if c != '母' else None) or (re.sub(r'\s', '', raw.get(c, '')) or '不明')
        return {**o, '父系': self.line.get(key(o['父']), '不明'), '母系': '不明', '母父系': self.line.get(key(o['母父']), '不明')}
